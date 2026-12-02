"""Score-dump merge contract: exact rank-order log-sum-exp, exact global top-k, lowest-id ties, and C11 writer verification."""
import math
import pathlib
import struct
import subprocess
import tempfile

import numpy as np

from host_c_compiler import compile_host_c

ROOT = pathlib.Path(__file__).resolve().parents[1]
TOP_K = 64
RECORD_ROW = 0x31574F52
RECORD_END = 0x31444E45
HEADER_FMT = "<8s10I32s32s32s"
ROW_PREFIX_FMT = "<IIQQIIIIIfd"
ROW_TAIL_FMT = f"<{TOP_K}I{TOP_K}f"
END_FMT = "<IIQQQQQQQ"


def bf16_to_f32(raw_bytes):
    u16 = np.frombuffer(raw_bytes, dtype=np.uint16)
    return (u16.astype(np.uint32) << 16).view(np.float32)


def read_rank_dump(path):
    blob = path.read_bytes()
    hdr_size = struct.calcsize(HEADER_FMT)
    assert len(blob) >= hdr_size, f"truncated header in {path}"
    hdr = struct.unpack_from(HEADER_FMT, blob, 0)
    magic, version, header_bytes, tp_rank, tp_degree, shard_begin, shard_end, vocab, hidden, top_k, tier2 = hdr[:11]
    assert magic.startswith(b"SPSD"), f"bad magic {magic!r}"
    assert version == 1 and header_bytes == hdr_size and top_k == TOP_K
    off = header_bytes
    prefix_size = struct.calcsize(ROW_PREFIX_FMT)
    tail_size = struct.calcsize(ROW_TAIL_FMT)
    end_size = struct.calcsize(END_FMT)
    rows = []
    end_record = None
    while off + 4 <= len(blob):
        (kind,) = struct.unpack_from("<I", blob, off)
        if kind == RECORD_ROW:
            assert off + prefix_size + tail_size <= len(blob), "truncated row record"
            pref = struct.unpack_from(ROW_PREFIX_FMT, blob, off)
            tail = struct.unpack_from(ROW_TAIL_FMT, blob, off + prefix_size)
            off += prefix_size + tail_size
            probe_count = pref[8]
            off += probe_count * 8
            rows.append({
                "flags": pref[1],
                "key": pref[2],
                "position": pref[4],
                "row_in_wave": pref[5],
                "local_max": pref[9],
                "local_sum_exp": pref[10],
                "top_ids": list(tail[:TOP_K]),
                "top_logits": list(tail[TOP_K:]),
            })
        elif kind == RECORD_END:
            assert off + end_size <= len(blob), "truncated end record"
            end_record = struct.unpack_from(END_FMT, blob, off)
            off += end_size
            break
        else:
            raise AssertionError(f"unknown record kind 0x{kind:08x}")
    return {
        "tp_rank": tp_rank,
        "tp_degree": tp_degree,
        "shard_begin": shard_begin,
        "shard_end": shard_end,
        "vocab": vocab,
        "hidden": hidden,
        "rows": rows,
        "end": end_record,
    }


def merge_rank_dumps(dumps):
    ordered = sorted(dumps, key=lambda d: d["tp_rank"])
    row_count = len(ordered[0]["rows"])
    merged = []
    for r in range(row_count):
        gmax = max(d["rows"][r]["local_max"] for d in ordered)
        gsum = 0.0
        cands = []
        for d in ordered:
            row = d["rows"][r]
            gsum += row["local_sum_exp"] * math.exp(float(row["local_max"]) - float(gmax))
            for tid, tlog in zip(row["top_ids"], row["top_logits"]):
                if tid != 0xFFFFFFFF:
                    cands.append((-float(tlog), int(tid), float(tlog)))
        cands.sort()
        top = cands[:TOP_K]
        merged.append({
            "logsumexp": float(gmax) + math.log(gsum),
            "top_ids": [c[1] for c in top],
            "top_logits": [c[2] for c in top],
        })
    return merged


def check_synthetic():
    rng = np.random.default_rng(7)
    tp, width, rows = 16, 96, 48
    logits = (rng.standard_normal((rows, tp * width)) * 3.0).astype(np.float32)
    logits[:, 7] = logits[:, 3]
    logits[0, :tp * width] = 1.25
    dumps = []
    for rank in range(tp):
        b, e = rank * width, (rank + 1) * width
        rank_rows = []
        for r in range(rows):
            shard = logits[r, b:e]
            lmax = float(np.max(shard))
            lsum = float(np.sum(np.exp(shard.astype(np.float64) - lmax)))
            order = np.lexsort((np.arange(width), -shard.astype(np.float64)))[:TOP_K]
            rank_rows.append({
                "local_max": lmax,
                "local_sum_exp": lsum,
                "top_ids": [int(b + i) for i in order],
                "top_logits": [float(shard[i]) for i in order],
            })
        dumps.append({"tp_rank": rank, "rows": rank_rows})
    merged = merge_rank_dumps(dumps)
    shuffled = merge_rank_dumps(list(reversed(dumps)))
    assert merged == shuffled, "rank permutation changed merged result"
    assert merged[0]["top_ids"] == list(range(TOP_K)), "all-equal row did not pick lowest IDs"
    ids = np.arange(tp * width)
    for r in range(rows):
        ref_lse = float(np.logaddexp.reduce(logits[r].astype(np.float64)))
        assert abs(merged[r]["logsumexp"] - ref_lse) < 1e-6, f"row {r} lse drift"
        ref_top = ids[np.lexsort((ids, -logits[r].astype(np.float64)))][:TOP_K].tolist()
        assert merged[r]["top_ids"] == ref_top, f"row {r} top-k mismatch"


def check_c11_writer(work):
    binary = work / "head_score_host"
    compile_host_c(
        ROOT / "tests" / "host_c" / "head_score_host.c",
        binary,
        extra_sources=(
            ROOT / "src" / "spark_score_dump.c",
            ROOT / "src" / "spark_sha256.c",
        ),
        skl2_headers=(),
        opt="-O1",
    )
    tp, rows, hidden, width, doc_rows, seed = 4, 6, 16, 96, 3, 17
    out_dir = work / "ok"
    out_dir.mkdir()
    subprocess.run(
        [str(binary), str(out_dir), str(tp), str(rows), str(hidden), str(width), str(doc_rows), str(seed), "-", "-"],
        check=True,
    )
    hid = bf16_to_f32((out_dir / "hidden.bf16").read_bytes()).reshape(rows, hidden)
    head = bf16_to_f32((out_dir / "head.bf16").read_bytes()).reshape(tp * width, hidden)
    logits = (hid.astype(np.float32) @ head.astype(np.float32).T).astype(np.float32)
    dumps = []
    for rank in range(tp):
        d = read_rank_dump(out_dir / f"rows.r{rank:02d}.bin")
        assert d["end"] is not None and d["end"][2] == rows, f"rank {rank} missing or wrong end record"
        assert len(d["rows"]) == rows
        dumps.append(d)
    merged = merge_rank_dumps(dumps)
    ids = np.arange(tp * width)
    for r in range(rows):
        ref_lse = float(np.logaddexp.reduce(logits[r].astype(np.float64)))
        assert abs(merged[r]["logsumexp"] - ref_lse) < 1e-4, f"c11 row {r} lse {merged[r]['logsumexp']} vs {ref_lse}"
        ref_top = ids[np.lexsort((ids, -logits[r].astype(np.float64)))][:TOP_K].tolist()
        assert merged[r]["top_ids"] == ref_top, f"c11 row {r} top-k mismatch"

    fail_dir = work / "fail"
    fail_dir.mkdir()
    subprocess.run(
        [str(binary), str(fail_dir), str(tp), str(rows), str(hidden), str(width), str(doc_rows), str(seed), "-", "-", "2"],
        check=True,
    )
    failed = read_rank_dump(fail_dir / "rows.r02.bin")
    assert failed["end"] is None, "failed rank unexpectedly wrote end record"


def main():
    check_synthetic()
    with tempfile.TemporaryDirectory(prefix="score_merge_") as tmp:
        check_c11_writer(pathlib.Path(tmp))
    print("PASS score merge: exact rank-order log-sum-exp, global top-64, lowest-id ties, C11 writer and failed-rank refusal")


if __name__ == "__main__":
    main()
