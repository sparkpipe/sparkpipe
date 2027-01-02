#!/usr/bin/env python3
import ctypes
import math
import pathlib
import random
import struct
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tests"))

import skl2_ast_c99


def bf16_u16_to_f32(h):
    return struct.unpack("<f", struct.pack("<I", (h & 0xFFFF) << 16))[0]


def f32_to_bf16_u16(x):
    u = struct.unpack("<I", struct.pack("<f", float(x)))[0]
    if (u & 0x7FFFFFFF) > 0x7F800000:
        return ((u >> 16) | 0x0040) & 0xFFFF
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16) & 0xFFFF


def build_c_codec_lib(tmpdir):
    ext = ".dylib" if sys.platform == "darwin" else ".so"
    so_path = pathlib.Path(tmpdir) / f"libf8c12_test{ext}"
    cmd = [
        "cc",
        "-std=c11",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-O2",
        "-shared",
        "-fPIC",
        f"-I{ROOT}/include",
        f"-I{ROOT}/src",
        str(ROOT / "src" / "spark_f8c12_codec.c"),
        "-o",
        str(so_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert res.returncode == 0, res.stderr
    return ctypes.CDLL(str(so_path))


class SparkFcOut(ctypes.Structure):
    _fields_ = [("buf", ctypes.c_void_p), ("cap", ctypes.c_uint64), ("written", ctypes.POINTER(ctypes.c_uint64))]


def _fc_sencode(lib, arr, rows, cols, buf, cap, written_ref):
    out = SparkFcOut(ctypes.cast(buf, ctypes.c_void_p), cap, ctypes.pointer(written_ref))
    return lib.spark_fc_sencode(arr, rows, cols, ctypes.byref(out))


class SparkF8c12Plan(ctypes.Structure):
    _fields_ = [
        ("high_base", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("element_count", ctypes.c_uint64),
        ("escape_count", ctypes.c_uint64),
        ("encoded_bytes", ctypes.c_uint64),
    ]


class SparkF8c12StripedPlan(ctypes.Structure):
    _fields_ = [
        ("row_count", ctypes.c_uint32),
        ("row_elements", ctypes.c_uint32),
        ("row_nibble_bytes", ctypes.c_uint32),
        ("total_escapes", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("reserved", ctypes.c_uint32),
        ("encoded_bytes", ctypes.c_uint64),
    ]


def test_f8c12_skl2_kernels():
    f8_path = str(ROOT / "skl2" / "kernels" / "f8c12.skl2")
    _lib, fns, _meta = skl2_ast_c99.compile_and_load([
        (
            f8_path,
            [
                "std_linear_f8c12_decode_dense_256",
                "std_linear_f8c12_decode_escapes_256",
                "std_linear_f8c12_gather_rows_256",
                "std_linear_f8c12_gemv_b1",
            ],
        )
    ])
    with tempfile.TemporaryDirectory() as tmp:
        c_lib = build_c_codec_lib(tmp)
        rng = random.Random(20261227)

        count = 4099
        raw_vals = []
        for i in range(count):
            if i % 400 == 0:
                raw_vals.append(rng.randrange(0, 65536))
            else:
                sign = rng.randrange(0, 2)
                pair = 56 + rng.randrange(0, 8)
                low = rng.randrange(0, 256)
                raw_vals.append((sign << 15) | (pair << 8) | low)
        in_arr = (ctypes.c_uint16 * count)(*raw_vals)
        plan = SparkF8c12Plan()
        assert c_lib.spark_fc_plan(in_arr, ctypes.c_uint64(count), ctypes.byref(plan)) == 0
        enc_buf = (ctypes.c_uint8 * plan.encoded_bytes)()
        written = ctypes.c_uint64(0)
        assert c_lib.spark_fc_encode(in_arr, ctypes.c_uint64(count), enc_buf, ctypes.c_uint64(plan.encoded_bytes), ctypes.byref(written)) == 0
        assert written.value == plan.encoded_bytes

        out_arr = (ctypes.c_uint16 * count)()
        fns["std_linear_f8c12_decode_dense_256"]((count + 255) // 256, 1, 1, 256, ctypes.addressof(enc_buf), ctypes.addressof(out_arr), plan.high_base, count)
        if plan.escape_count > 0:
            fns["std_linear_f8c12_decode_escapes_256"]((plan.escape_count + 255) // 256, 1, 1, 256, ctypes.addressof(enc_buf), ctypes.addressof(out_arr), count, plan.escape_count)
        assert list(out_arr) == raw_vals, "SKL2 flat F8C12 decode did not match bit-for-bit"

        rows, cols = 16, 257
        mat = []
        for r in range(rows):
            base = 50 + (r % 16)
            for c in range(cols):
                if (r * cols + c) % 300 == 0:
                    mat.append(rng.randrange(0, 65536))
                else:
                    sign = rng.randrange(0, 2)
                    pair = base + rng.randrange(0, 8)
                    low = rng.randrange(0, 256)
                    mat.append((sign << 15) | (pair << 8) | low)
        mat_arr = (ctypes.c_uint16 * (rows * cols))(*mat)
        splan = SparkF8c12StripedPlan()
        assert c_lib.spark_fc_splan(mat_arr, rows, cols, ctypes.byref(splan)) == 0
        senc = (ctypes.c_uint8 * splan.encoded_bytes)()
        swritten = ctypes.c_uint64(0)
        assert _fc_sencode(c_lib, mat_arr, rows, cols, senc, ctypes.c_uint64(splan.encoded_bytes), swritten) == 0
        assert swritten.value == splan.encoded_bytes

        picks = [13, 0, 7, 15, 2]
        pick_arr = (ctypes.c_uint32 * len(picks))(*picks)
        gout = (ctypes.c_uint16 * (len(picks) * cols))()
        fns["std_linear_f8c12_gather_rows_256"](len(picks), 1, 1, 256, ctypes.addressof(senc), ctypes.addressof(pick_arr), ctypes.addressof(gout), len(picks), rows, cols, splan.row_nibble_bytes, splan.total_escapes)
        for idx, r in enumerate(picks):
            got = list(gout[idx * cols : (idx + 1) * cols])
            exp = mat[r * cols : (r + 1) * cols]
            assert got == exp, f"SKL2 striped gather mismatch at row {r}"

        gemv_rows, gemv_cols = 12, 128
        w_mat = []
        for r in range(gemv_rows):
            for c in range(gemv_cols):
                val = rng.gauss(0.0, 0.05)
                if (r * gemv_cols + c) % 250 == 0:
                    val = rng.choice([-4.0, 4.0, 0.0])
                w_mat.append(f32_to_bf16_u16(val))
        x_vec = [f32_to_bf16_u16(rng.gauss(0.0, 0.5)) for _ in range(gemv_cols)]
        w_arr = (ctypes.c_uint16 * (gemv_rows * gemv_cols))(*w_mat)
        x_arr = (ctypes.c_uint16 * gemv_cols)(*x_vec)
        gplan = SparkF8c12StripedPlan()
        assert c_lib.spark_fc_splan(w_arr, gemv_rows, gemv_cols, ctypes.byref(gplan)) == 0
        genc = (ctypes.c_uint8 * gplan.encoded_bytes)()
        assert _fc_sencode(c_lib, w_arr, gemv_rows, gemv_cols, genc, ctypes.c_uint64(gplan.encoded_bytes), swritten) == 0
        y_arr = (ctypes.c_uint16 * gemv_rows)()
        fns["std_linear_f8c12_gemv_b1"]((gemv_rows + 3) // 4, 1, 1, 128, ctypes.addressof(genc), ctypes.addressof(x_arr), ctypes.addressof(y_arr), gemv_rows, gemv_cols, gplan.row_nibble_bytes, gplan.total_escapes)
        for r in range(gemv_rows):
            ref = 0.0
            for c in range(gemv_cols):
                ref += bf16_u16_to_f32(w_mat[r * gemv_cols + c]) * bf16_u16_to_f32(x_vec[c])
            got_f = bf16_u16_to_f32(y_arr[r])
            exp_f = bf16_u16_to_f32(f32_to_bf16_u16(ref))
            assert math.isclose(got_f, exp_f, rel_tol=1e-2, abs_tol=1e-3), f"GEMV row {r}: got={got_f} exp={exp_f}"

    print("PASS skl2 F8C12 flat decode, striped row gather, and fused GEMV all verified")


if __name__ == "__main__":
    test_f8c12_skl2_kernels()
