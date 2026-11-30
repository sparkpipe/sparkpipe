#!/usr/bin/env python3
"""Inkling-2-Loop (Inkling-2-Mini NVFP4 / Inkling-2-Small MXFP8) checkpoint -> TP named stage packs.

Pure Python stdlib (no numpy required). Supports TP=1, 2, 4, 8, 16. Zero-loss
passthrough of NVFP4 E2M1 + UE4M3 block scales with per-expert F32 global scale
(amax / outer_scale_denominator) prepended as a SparkPipe NVFP4 scale blob.
"""

import argparse
import array
import hashlib
import json
import math
import mmap
import struct
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from spark_named_pack import (  # noqa: E402
    NAMED_PACK_ALIGN,
    NAMED_PACK_MAGIC,
    NAMED_PACK_VERSION,
    PayloadWriter,
    assemble,
    file_sha256,
    source_identity,
)

TP = 1
PREFIX = "model.llm."
EXPERTS_MAGIC = 0x58504557
EXPERTS_VERSION = 2
ITEM_BYTES = {"BF16": 2, "F32": 4, "U8": 1, "F8_E4M3": 1}


class PackFailure(RuntimeError):
    pass


class Checkpoint:
    def __init__(self, directory):
        self.directory = Path(directory)
        self.weight_map = json.loads((self.directory / "model.safetensors.index.json").read_text())["weight_map"]
        self.shards = {}

    def _open(self, shard):
        if shard not in self.shards:
            fh = open(self.directory / shard, "rb")
            mm = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ)
            length = struct.unpack("<Q", mm[:8])[0]
            header = json.loads(mm[8 : 8 + length])
            self.shards[shard] = (fh, mm, 8 + length, header)
        return self.shards[shard]

    def _meta(self, name):
        shard = self.weight_map.get(name)
        if shard is None:
            raise PackFailure(f"checkpoint has no tensor {name}")
        _, mm, base, header = self._open(shard)
        return mm, base, header[name]

    def raw_view(self, name, expected_dtype, shape):
        mm, base, meta = self._meta(name)
        if meta["dtype"] != expected_dtype or tuple(meta["shape"]) != tuple(shape):
            raise PackFailure(f"{name}: {meta['dtype']} {meta['shape']}, expected {expected_dtype} {list(shape)}")
        begin, end = meta["data_offsets"]
        expected_bytes = math.prod(shape) * ITEM_BYTES[expected_dtype]
        if end - begin != expected_bytes:
            raise PackFailure(f"{name}: byte size {end - begin}, expected {expected_bytes}")
        return memoryview(mm)[base + begin : base + end]

    def bf16_bytes(self, name, shape):
        return bytes(self.raw_view(name, "BF16", shape))

    def f32_bytes(self, name, shape):
        mm, base, meta = self._meta(name)
        if tuple(meta["shape"]) != tuple(shape):
            raise PackFailure(f"{name}: shape {meta['shape']}, expected {list(shape)}")
        begin, end = meta["data_offsets"]
        raw = memoryview(mm)[base + begin : base + end]
        if meta["dtype"] == "F32":
            return bytes(raw)
        if meta["dtype"] == "BF16":
            u16 = array.array("H")
            u16.frombytes(raw)
            u32 = array.array("I", (v << 16 for v in u16))
            return u32.tobytes()
        raise PackFailure(f"{name}: unsupported dtype {meta['dtype']} for f32")

    def f32_list(self, name, shape):
        raw = self.f32_bytes(name, shape)
        arr = array.array("f")
        arr.frombytes(raw)
        return arr

    def close(self):
        for fh, mm, _, _ in self.shards.values():
            try:
                mm.close()
            except BufferError:
                pass
            fh.close()
        self.shards.clear()

    def dtype_of(self, name):
        _, _, meta = self._meta(name)
        return meta["dtype"]


class RankPacks:
    def __init__(self, out_dir, resume, ranks, prefix, identity):
        self.out_dir = Path(out_dir)
        self.ranks = ranks
        self.prefix = prefix
        self.writers = {
            rank: PayloadWriter(self.payload(rank), identity, resume=resume and self.payload(rank).exists())
            for rank in ranks
        }

    def payload(self, rank):
        return self.out_dir / f"{self.prefix}.tp{TP}.rank{rank:02d}.pack.payload"

    def final(self, rank):
        return self.out_dir / f"{self.prefix}.tp{TP}.rank{rank:02d}.pack"

    def add_bytes(self, rank, name, raw_bytes, kind, shape):
        if rank in self.writers:
            self.writers[rank].add(name, raw_bytes, kind, shape)

    def replicated_bytes(self, name, raw_bytes, kind, shape):
        for rank in self.ranks:
            self.add_bytes(rank, name, raw_bytes, kind, shape)


def transpose_f32_2d(raw_bytes, rows, cols):
    src = array.array("f")
    src.frombytes(raw_bytes)
    dst = array.array("f", [0.0]) * (rows * cols)
    for r in range(rows):
        base = r * cols
        for c in range(cols):
            dst[c * rows + r] = src[base + c]
    return dst.tobytes()


def deinterleave_3d(view, n_exp, rows2, row_bytes):
    half = rows2 // 2
    stride_e = rows2 * row_bytes
    w1 = bytearray(n_exp * half * row_bytes)
    w3 = bytearray(n_exp * half * row_bytes)
    dst_off = 0
    for e in range(n_exp):
        e_base = e * stride_e
        for i in range(half):
            s0 = e_base + (2 * i) * row_bytes
            s1 = s0 + row_bytes
            w1[dst_off : dst_off + row_bytes] = view[s0:s1]
            w3[dst_off : dst_off + row_bytes] = view[s1 : s1 + row_bytes]
            dst_off += row_bytes
    return bytes(w1), bytes(w3)


def pack_layer(checkpoint, packs, text, layer):
    hidden = text["hidden_size"]
    heads = text["num_attention_heads"]
    kv_heads = text["num_key_value_heads"]
    head_dim = text["head_dim"]
    d_rel = text["d_rel"]
    rel_extent = text["rel_extent"]
    k_conv = text["sconv_kernel_size"]
    experts = text["n_routed_experts"]
    inter = text["intermediate_size"]
    loop = text["loop_config"]
    is_loop = loop["core_start"] <= layer < loop["core_end"]
    is_full = layer not in set(text["local_layer_ids"])

    q_width = heads * head_dim
    kv_width = kv_heads * head_dim
    r_width = heads * d_rel
    p = f"{PREFIX}layers.{layer}."
    name = f"layers.{layer}."

    if layer > 0:
        aq_shape = (3, hidden) if is_full else (hidden,)
        packs.replicated_bytes(name + "attn_res.attn_query", checkpoint.f32_bytes(f"{PREFIX}attn_res.attn_queries.{layer - 1}", aq_shape), "f32", aq_shape)
    packs.replicated_bytes(name + "attn_res.mlp_query", checkpoint.f32_bytes(f"{PREFIX}attn_res.mlp_queries.{layer}", (hidden,)), "f32", (hidden,))

    if is_full:
        packs.replicated_bytes(name + "q_input_norm", checkpoint.f32_bytes(p + "q_input_norm.weight", (hidden,)), "f32", (hidden,))
        packs.replicated_bytes(name + "k_input_norm", checkpoint.f32_bytes(p + "k_input_norm.weight", (hidden,)), "f32", (hidden,))
        packs.replicated_bytes(name + "v_input_norm", checkpoint.f32_bytes(p + "v_input_norm.weight", (hidden,)), "f32", (hidden,))
    else:
        packs.replicated_bytes(name + "attn_norm", checkpoint.f32_bytes(p + "attn_norm.weight", (hidden,)), "f32", (hidden,))
    packs.replicated_bytes(name + "mlp_norm", checkpoint.f32_bytes(p + "mlp_norm.weight", (hidden,)), "f32", (hidden,))

    packs.replicated_bytes(name + "attn.q_proj", checkpoint.bf16_bytes(p + "attn.wq_du.weight", (q_width, hidden)), "bf16", (q_width, hidden))
    packs.replicated_bytes(name + "attn.k_proj", checkpoint.bf16_bytes(p + "attn.wk_dv.weight", (kv_width, hidden)), "bf16", (kv_width, hidden))
    packs.replicated_bytes(name + "attn.v_proj", checkpoint.bf16_bytes(p + "attn.wv_dv.weight", (kv_width, hidden)), "bf16", (kv_width, hidden))
    packs.replicated_bytes(name + "attn.r_proj", checkpoint.bf16_bytes(p + "attn.wr_du.weight", (r_width, hidden)), "bf16", (r_width, hidden))
    packs.replicated_bytes(name + "attn.gate_attn", checkpoint.bf16_bytes(p + "attn.gate_attn.weight", (q_width, hidden)), "bf16", (q_width, hidden))
    packs.replicated_bytes(name + "attn.sink_proj", checkpoint.bf16_bytes(p + "attn.attn_sink_proj.weight", (heads, hidden)), "bf16", (heads, hidden))
    packs.replicated_bytes(name + "attn.o_proj", checkpoint.bf16_bytes(p + "attn.wo_ud.weight", (hidden, q_width)), "bf16", (hidden, q_width))

    packs.replicated_bytes(name + "attn.q_clip_scale", checkpoint.f32_bytes(p + "attn.q_l2_clip.scale", (heads, head_dim)), "f32", (heads, head_dim))
    packs.replicated_bytes(name + "attn.rel_clip_scale", checkpoint.f32_bytes(p + "attn.rel_l2_clip.scale", (heads, d_rel)), "f32", (heads, d_rel))
    rel_proj_raw = checkpoint.f32_bytes(p + "attn.rel_logits_proj.proj", (d_rel, rel_extent))
    packs.replicated_bytes(name + "attn.rel_proj_t", transpose_f32_2d(rel_proj_raw, d_rel, rel_extent), "f32", (rel_extent, d_rel))

    if is_full:
        packs.replicated_bytes(name + "attn.k_sconv_static", checkpoint.f32_bytes(p + "attn.k_sconv.static_w", (k_conv, kv_width)), "f32", (k_conv, kv_width))
        packs.replicated_bytes(name + "attn.k_sconv_proj", checkpoint.bf16_bytes(p + "attn.k_sconv.weight_proj", (kv_heads * k_conv, hidden)), "bf16", (kv_heads * k_conv, hidden))
        packs.replicated_bytes(name + "attn.v_sconv_static", checkpoint.f32_bytes(p + "attn.v_sconv.static_w", (k_conv, kv_width)), "f32", (k_conv, kv_width))
        packs.replicated_bytes(name + "attn.v_sconv_proj", checkpoint.bf16_bytes(p + "attn.v_sconv.weight_proj", (kv_heads * k_conv, hidden)), "bf16", (kv_heads * k_conv, hidden))
    else:
        packs.replicated_bytes(name + "attn.k_sconv", checkpoint.f32_bytes(p + "attn.k_sconv.weight", (kv_width, 1, k_conv)), "f32", (kv_width, k_conv))
        packs.replicated_bytes(name + "attn.v_sconv", checkpoint.f32_bytes(p + "attn.v_sconv.weight", (kv_width, 1, k_conv)), "f32", (kv_width, k_conv))

    packs.replicated_bytes(name + "attn_sconv", checkpoint.f32_bytes(p + "attn_sconv.weight", (hidden, 1, k_conv)), "f32", (hidden, k_conv))
    packs.replicated_bytes(name + "mlp_sconv", checkpoint.f32_bytes(p + "mlp_sconv.weight", (hidden, 1, k_conv)), "f32", (hidden, k_conv))

    if is_loop:
        gate_rank = loop["gate_rank"]
        for ck, dst_k in (("attn", "q"), ("k", "k"), ("v", "v"), ("mlp", "mlp")):
            cp = f"{p}controllers.{ck}."
            packs.replicated_bytes(name + f"ctrl.{dst_k}.down", checkpoint.bf16_bytes(cp + "down_weight", (gate_rank, 2 * hidden)), "bf16", (gate_rank, 2 * hidden))
            packs.replicated_bytes(name + f"ctrl.{dst_k}.forget", checkpoint.bf16_bytes(cp + "forget_weight", (hidden, gate_rank)), "bf16", (hidden, gate_rank))
            packs.replicated_bytes(name + f"ctrl.{dst_k}.gain", checkpoint.bf16_bytes(cp + "gain_weight", (hidden, gate_rank)), "bf16", (hidden, gate_rank))

    packs.replicated_bytes(name + "mlp.gate.weight", checkpoint.bf16_bytes(p + "mlp.gate.weight", (experts, hidden)), "bf16", (experts, hidden))
    packs.replicated_bytes(name + "mlp.gate.bias", checkpoint.f32_bytes(p + "mlp.gate.bias", (experts,)), "f32", (experts,))

    local_e = experts // TP
    w13_dtype = checkpoint.dtype_of(p + "mlp.experts.w13_weight")
    if w13_dtype == "F8_E4M3":
        w13_v = checkpoint.raw_view(p + "mlp.experts.w13_weight", "F8_E4M3", (experts, 2 * inter, hidden))
        w13_sc_v = checkpoint.raw_view(p + "mlp.experts.w13_weight_scale", "U8", (experts, 2 * inter, hidden // 32))
        w2_v = checkpoint.raw_view(p + "mlp.experts.w2_weight", "F8_E4M3", (experts, hidden, inter))
        w2_sc_v = checkpoint.raw_view(p + "mlp.experts.w2_weight_scale", "U8", (experts, hidden, inter // 32))
        w13_e_b, w13_sc_e_b = 2 * inter * hidden, 2 * inter * (hidden // 32)
        w2_e_b, w2_sc_e_b = hidden * inter, hidden * (inter // 32)
        for rank in packs.ranks:
            lo, hi = rank * local_e, (rank + 1) * local_e
            w1, w3 = deinterleave_3d(w13_v[lo * w13_e_b : hi * w13_e_b], local_e, 2 * inter, hidden)
            w1_sc, w3_sc = deinterleave_3d(w13_sc_v[lo * w13_sc_e_b : hi * w13_sc_e_b], local_e, 2 * inter, hidden // 32)
            packs.add_bytes(rank, name + "mlp.w1", w1, "u8", (local_e, inter, hidden))
            packs.add_bytes(rank, name + "mlp.w1_scale", w1_sc, "u8", (local_e, inter, hidden // 32))
            packs.add_bytes(rank, name + "mlp.w3", w3, "u8", (local_e, inter, hidden))
            packs.add_bytes(rank, name + "mlp.w3_scale", w3_sc, "u8", (local_e, inter, hidden // 32))
            packs.add_bytes(rank, name + "mlp.w2", bytes(w2_v[lo * w2_e_b : hi * w2_e_b]), "u8", (local_e, hidden, inter))
            packs.add_bytes(rank, name + "mlp.w2_scale", bytes(w2_sc_v[lo * w2_sc_e_b : hi * w2_sc_e_b]), "u8", (local_e, hidden, inter // 32))
        return True

    w13_v = checkpoint.raw_view(p + "mlp.experts.w13_weight", "U8", (experts, 2 * inter, hidden // 2))
    w13_sc_v = checkpoint.raw_view(p + "mlp.experts.w13_weight_scale", "F8_E4M3", (experts, 2 * inter, hidden // 16))
    w13_amax = checkpoint.f32_list(p + "mlp.experts.w13_weight_amax", (experts,))
    w13_den = float(checkpoint.f32_list(p + "mlp.experts.w13_weight_outer_scale_denominator", (1,))[0])
    w13_gs = [v / w13_den for v in w13_amax]

    w2_v = checkpoint.raw_view(p + "mlp.experts.w2_weight", "U8", (experts, hidden, inter // 2))
    w2_sc_v = checkpoint.raw_view(p + "mlp.experts.w2_weight_scale", "F8_E4M3", (experts, hidden, inter // 16))
    w2_amax = checkpoint.f32_list(p + "mlp.experts.w2_weight_amax", (experts,))
    w2_den = float(checkpoint.f32_list(p + "mlp.experts.w2_weight_outer_scale_denominator", (1,))[0])
    w2_gs = [v / w2_den for v in w2_amax]

    w13_e_bytes = 2 * inter * (hidden // 2)
    w13_sc_e_bytes = 2 * inter * (hidden // 16)
    w2_e_bytes = hidden * (inter // 2)
    w2_sc_e_bytes = hidden * (inter // 16)
    for rank in packs.ranks:
        lo, hi = rank * local_e, (rank + 1) * local_e
        w1, w3 = deinterleave_3d(w13_v[lo * w13_e_bytes : hi * w13_e_bytes], local_e, 2 * inter, hidden // 2)
        w1_sc, w3_sc = deinterleave_3d(w13_sc_v[lo * w13_sc_e_bytes : hi * w13_sc_e_bytes], local_e, 2 * inter, hidden // 16)
        gs13_b = struct.pack(f"<{local_e}f", *w13_gs[lo:hi])
        packs.add_bytes(rank, name + "mlp.w1", w1, "u8", (local_e, inter, hidden // 2))
        raw_s1 = gs13_b + w1_sc
        packs.add_bytes(rank, name + "mlp.w1_scale", raw_s1, "u8", (len(raw_s1),))
        packs.add_bytes(rank, name + "mlp.w3", w3, "u8", (local_e, inter, hidden // 2))
        raw_s3 = gs13_b + w3_sc
        packs.add_bytes(rank, name + "mlp.w3_scale", raw_s3, "u8", (len(raw_s3),))

        w2_b = bytes(w2_v[lo * w2_e_bytes : hi * w2_e_bytes])
        w2_sc_b = bytes(w2_sc_v[lo * w2_sc_e_bytes : hi * w2_sc_e_bytes])
        gs2_b = struct.pack(f"<{local_e}f", *w2_gs[lo:hi])
        packs.add_bytes(rank, name + "mlp.w2", w2_b, "u8", (local_e, hidden, inter // 2))
        raw_s2 = gs2_b + w2_sc_b
        packs.add_bytes(rank, name + "mlp.w2_scale", raw_s2, "u8", (len(raw_s2),))
    return False


def finish(packs, text, revision, contract_sha256, mxfp8_layer_mask):
    loop = text["loop_config"]
    for rank in packs.ranks:
        writer = packs.writers[rank]
        writer.close()
        config = {
            "model": "inkling2_mini",
            "revision": revision,
            "contract_sha256": contract_sha256,
            "tp_degree": TP,
            "tp_rank": rank,
            "hidden": text["hidden_size"],
            "layers": text["num_hidden_layers"],
            "vocab": text["vocab_size"],
            "unpadded_vocab": text["unpadded_vocab_size"],
            "heads": text["num_attention_heads"],
            "kv_heads": text["num_key_value_heads"],
            "head_dim": text["head_dim"],
            "d_rel": text["d_rel"],
            "rel_extent": text["rel_extent"],
            "sliding_window": text["sliding_window_size"],
            "sconv_kernel": text["sconv_kernel_size"],
            "attn_res_block": text["n_layers_per_attn_res_block"],
            "experts": text["n_routed_experts"],
            "top_k": text["num_experts_per_tok"],
            "intermediate": text["intermediate_size"],
            "loop_start": loop["core_start"],
            "loop_end": loop["core_end"],
            "loop_passes": loop["num_passes"],
            "gate_rank": loop["gate_rank"],
            "mxfp8_layer_mask": mxfp8_layer_mask,
            "expert_codec": "nvfp4_mxfp8",
        }
        out = packs.final(rank)
        assemble(out, packs.payload(rank), NAMED_PACK_MAGIC, NAMED_PACK_VERSION, NAMED_PACK_ALIGN, "inkling2_mini", config, writer.manifest)
        digest = file_sha256(out)
        size = out.stat().st_size
        (out.parent / f"{out.name}.sha256").write_text(f"{digest}  {out.name}\n")
        (out.parent / f"{out.name}.experts").write_bytes(
            struct.pack("<IIII", EXPERTS_MAGIC, EXPERTS_VERSION, 0, 0)
        )
        print(f"rank {rank:02d} {size} {digest}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--contract", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--tp-degree", type=int, choices=(1, 2, 4, 8, 16), default=1)
    parser.add_argument("--ranks")
    args = parser.parse_args()
    global TP
    TP = args.tp_degree
    args.ranks = args.ranks or ",".join(str(r) for r in range(TP))
    ranks = sorted({int(r) for r in args.ranks.split(",")})
    if not ranks or ranks[0] < 0 or ranks[-1] >= TP:
        raise PackFailure(f"--ranks must name ranks in 0..{TP - 1}")
    text = json.loads((args.checkpoint / "config.json").read_text())["text_config"]
    if text["vocab_size"] % TP or text["n_routed_experts"] % TP:
        raise PackFailure(f"vocab {text['vocab_size']} or experts {text['n_routed_experts']} not divisible by TP={TP}")
    receipt = args.checkpoint / "DOWNLOAD-RECEIPT.json"
    revision = json.loads(receipt.read_text()).get("revision", "unknown") if receipt.exists() else "unknown"
    contract_sha256 = hashlib.sha256(args.contract.read_bytes()).hexdigest()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = Checkpoint(args.checkpoint)
    try:
        packs = RankPacks(
            args.output_dir,
            args.resume,
            ranks,
            "inkling2_mini",
            source_identity(args.checkpoint, "inkling2_pack", files=(args.contract,)),
        )
        hidden, vocab = text["hidden_size"], text["vocab_size"]
        vocab_rows = vocab // TP
        row_b = hidden * 2
        embed_v = checkpoint.raw_view(PREFIX + "embed.weight", "BF16", (vocab, hidden))
        head_v = checkpoint.raw_view(PREFIX + "unembed.weight", "BF16", (vocab, hidden))
        for rank in ranks:
            lo, hi = rank * vocab_rows * row_b, (rank + 1) * vocab_rows * row_b
            packs.add_bytes(rank, "embed", bytes(embed_v[lo:hi]), "bf16", (vocab_rows, hidden))
            packs.add_bytes(rank, "head", bytes(head_v[lo:hi]), "bf16", (vocab_rows, hidden))
        packs.replicated_bytes("embed_norm", checkpoint.f32_bytes(PREFIX + "embed_norm.weight", (hidden,)), "f32", (hidden,))
        packs.replicated_bytes("head_norm", checkpoint.f32_bytes(PREFIX + "norm.weight", (hidden,)), "f32", (hidden,))
        packs.replicated_bytes("attn_res.output_query", checkpoint.f32_bytes(PREFIX + "attn_res.output_query", (hidden,)), "f32", (hidden,))

        loop = text["loop_config"]
        n_loop = loop["core_end"] - loop["core_start"]
        q_mlp = checkpoint.f32_bytes(PREFIX + "middle_cycle_cross_pass_queries", (2 * n_loop, hidden))
        k_v = checkpoint.f32_bytes(PREFIX + "middle_cycle_cross_pass_kv_queries", (2 * n_loop, hidden))
        hb = hidden * 4
        merged = bytearray(n_loop * 4 * hb)
        for i in range(n_loop):
            d = i * 4 * hb
            merged[d : d + hb] = q_mlp[(2 * i) * hb : (2 * i + 1) * hb]
            merged[d + hb : d + 3 * hb] = k_v[(2 * i) * hb : (2 * i + 2) * hb]
            merged[d + 3 * hb : d + 4 * hb] = q_mlp[(2 * i + 1) * hb : (2 * i + 2) * hb]
        packs.replicated_bytes("loop.message_queries", bytes(merged), "f32", (n_loop, 4, hidden))

        mxfp8_mask = 0
        for layer in range(text["num_hidden_layers"]):
            is_mx = pack_layer(checkpoint, packs, text, layer)
            if is_mx:
                mxfp8_mask |= 1 << layer
            print(f"layer {layer} packed ({'mxfp8' if is_mx else 'nvfp4'})", flush=True)
        finish(packs, text, revision, contract_sha256, mxfp8_mask)
    finally:
        checkpoint.close()
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except PackFailure as error:
        print(f"inkling2_pack FAIL: {error}", file=sys.stderr)
        sys.exit(1)
