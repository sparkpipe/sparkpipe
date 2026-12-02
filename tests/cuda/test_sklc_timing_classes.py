import ctypes
import os
import pathlib
import struct
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[2]

CUBIN_HELPER_C = r'''
#include "sklc_isa_sm121.h"

static size_t emit_prologue(Skl2Insn *out) {
    out[0] = isa_encode_ldcu(4, ISA_C0_GLOBAL_DESC, 64, 0, 1, 0);
    out[1] = isa_encode_ldc(0, ISA_C0_PARAM_BASE, 64, 1, 1, 0);
    out[2] = isa_encode_nop(15, 0, 0x3);
    return 3;
}

int build_timing_cubin(int case_id, uint32_t st, uint8_t **out_ptr, size_t *out_len) {
    Skl2Insn insns[64];
    size_t n = emit_prologue(insns);
    if (case_id == 0) {
        insns[n++] = isa_encode_mov_i(2, isa_f32_bits(1.0), ISA_PT, 0, 15, 0);
        insns[n++] = isa_encode_mov_i(3, isa_f32_bits(2.0), ISA_PT, 0, 15, 0);
        insns[n++] = isa_encode_mov_i(4, isa_f32_bits(99.0), ISA_PT, 0, 15, 0);
        insns[n++] = isa_encode_ffma_r(4, 2, 3, 2, ISA_PT, 0, st, 0, 0);
        insns[n++] = isa_encode_ffma_r(5, 4, 3, 2, ISA_PT, 0, 15, 0, 0);
        insns[n++] = isa_encode_stg(0, 5, 4, ISA_STG_W_32, ISA_STG_CACHE_DEFAULT, 0, ISA_PT, 0, 7, 15, 0);
        insns[n++] = isa_encode_exit(ISA_PT, 0, 5, 0, 0);
    } else if (case_id == 1) {
        insns[n++] = isa_encode_mov_i(2, 10, ISA_PT, 0, 15, 0);
        insns[n++] = isa_encode_mov_i(3, 5, ISA_PT, 0, 15, 0);
        insns[n++] = isa_encode_mov_i(4, 999, ISA_PT, 0, 15, 0);
        insns[n++] = isa_encode_iadd3_r(4, 2, 3, ISA_RZ, 0, 0, ISA_PT, 0, st, 0);
        insns[n++] = isa_encode_iadd3_r(5, 4, 3, ISA_RZ, 0, 0, ISA_PT, 0, 15, 0);
        insns[n++] = isa_encode_stg(0, 5, 4, ISA_STG_W_32, ISA_STG_CACHE_DEFAULT, 0, ISA_PT, 0, 7, 15, 0);
        insns[n++] = isa_encode_exit(ISA_PT, 0, 5, 0, 0);
    } else if (case_id == 2) {
        insns[n++] = isa_encode_mov_i(2, 7, ISA_PT, 0, 15, 0);
        insns[n++] = isa_encode_mov_i(3, 6, ISA_PT, 0, 15, 0);
        insns[n++] = isa_encode_mov_i(4, 999, ISA_PT, 0, 15, 0);
        insns[n++] = isa_encode_imad_r(4, 2, 3, ISA_RZ, st, 0);
        insns[n++] = isa_encode_iadd3_r(5, 4, 3, ISA_RZ, 0, 0, ISA_PT, 0, 15, 0);
        insns[n++] = isa_encode_stg(0, 5, 4, ISA_STG_W_32, ISA_STG_CACHE_DEFAULT, 0, ISA_PT, 0, 7, 15, 0);
        insns[n++] = isa_encode_exit(ISA_PT, 0, 5, 0, 0);
    } else if (case_id == 3) {
        insns[n++] = isa_encode_mov_i(2, 10, ISA_PT, 0, 15, 0);
        insns[n++] = isa_encode_mov_i(3, 5, ISA_PT, 0, 15, 0);
        insns[n++] = isa_encode_mov_i(6, 111, ISA_PT, 0, 15, 0);
        insns[n++] = isa_encode_mov_i(7, 222, ISA_PT, 0, 15, 0);
        insns[n++] = isa_encode_isetp_r(0, 3, 2, ISA_CMP_GT, 1, 0, 15, 0);
        insns[n++] = isa_encode_isetp_r(0, 2, 3, ISA_CMP_GT, 1, 0, st, 0);
        insns[n++] = isa_encode_sel_r(5, 6, 7, 0, 0, 15, 0);
        insns[n++] = isa_encode_stg(0, 5, 4, ISA_STG_W_32, ISA_STG_CACHE_DEFAULT, 0, ISA_PT, 0, 7, 15, 0);
        insns[n++] = isa_encode_exit(ISA_PT, 0, 5, 0, 0);
    } else if (case_id == 4) {
        insns[n++] = isa_encode_mov_i(2, 10, ISA_PT, 0, 15, 0);
        insns[n++] = isa_encode_mov_i(3, 5, ISA_PT, 0, 15, 0);
        insns[n++] = isa_encode_mov_i(5, 222, ISA_PT, 0, 15, 0);
        insns[n++] = isa_encode_isetp_r(0, 3, 2, ISA_CMP_GT, 1, 0, 15, 0);
        insns[n++] = isa_encode_isetp_r(0, 2, 3, ISA_CMP_GT, 1, 0, st, 0);
        insns[n++] = isa_encode_mov_i(5, 111, 0, 0, 15, 0);
        insns[n++] = isa_encode_stg(0, 5, 4, ISA_STG_W_32, ISA_STG_CACHE_DEFAULT, 0, ISA_PT, 0, 7, 15, 0);
        insns[n++] = isa_encode_exit(ISA_PT, 0, 5, 0, 0);
    } else if (case_id == 5) {
        insns[n++] = isa_encode_mov_i(2, 0xFFFFFFFFu, ISA_PT, 0, 15, 0);
        insns[n++] = isa_encode_mov_i(3, 0, ISA_PT, 0, 15, 0);
        insns[n++] = isa_encode_mov_i(4, 1, ISA_PT, 0, 15, 0);
        insns[n++] = isa_encode_mov_i(5, 0, ISA_PT, 0, 15, 0);
        insns[n++] = isa_encode_mov_i(6, 0x1234, ISA_PT, 0, 15, 0);
        insns[n++] = isa_encode_mov_i(7, 0x5678, ISA_PT, 0, 15, 0);
        insns[n++] = isa_encode_iadd64(6, 2, 4, 0, 0, st, 0);
        insns[n++] = isa_encode_iadd64(8, 6, 4, 0, 0, 15, 0);
        insns[n++] = isa_encode_stg(0, 9, 4, ISA_STG_W_32, ISA_STG_CACHE_DEFAULT, 0, ISA_PT, 0, 7, 15, 0);
        insns[n++] = isa_encode_exit(ISA_PT, 0, 5, 0, 0);
    } else if (case_id == 6) {
        for (uint32_t r = 4; r <= 9; ++r)
            insns[n++] = isa_encode_mov_i(r, 0x3F803F80u, ISA_PT, 0, 5, 0);
        for (uint32_t r = 12; r <= 15; ++r)
            insns[n++] = isa_encode_mov_i(r, 0, ISA_PT, 0, r == 15 ? 15 : 5, 0);
        insns[n++] = isa_encode_hmma_16816_f32_bf16(12, 4, 8, 12, 0, st > 15 ? 15 : st, 0);
        if (st > 15) insns[n++] = isa_encode_nop(st - 15, 0, 0);
        insns[n++] = isa_encode_fadd_i(20, 12, 1.0, 0, ISA_PT, 0, 15, 0);
        insns[n++] = isa_encode_stg(0, 20, 4, ISA_STG_W_32, ISA_STG_CACHE_DEFAULT, 0, ISA_PT, 0, 7, 15, 0);
        insns[n++] = isa_encode_exit(ISA_PT, 0, 5, 0, 0);
    } else {
        return -1;
    }
    Skl2ParamMeta param = { "out", "ptr", 8, 8, 0 };
    Skl2KernelImage img;
    memset(&img, 0, sizeof(img));
    img.name = "k";
    img.insns = insns;
    img.insn_count = n;
    img.params = &param;
    img.param_count = 1;
    img.param_bytes = 8;
    img.registers = 32;
    img.max_threads = 32;
    Skl2KernelImage *imgs[1] = { &img };
    Skl2Err err;
    memset(&err, 0, sizeof(err));
    Skl2Buf cubin;
    skl2_buf_init(&cubin);
    sklc_build_cubin(&err, imgs, 1, "sm121", &cubin);
    *out_ptr = cubin.data;
    *out_len = cubin.len;
    return 0;
}

void free_timing_cubin(uint8_t *ptr) { free(ptr); }
'''


def load_helper(tmp_dir):
    c_path = pathlib.Path(tmp_dir) / "timing_helper.c"
    so_path = pathlib.Path(tmp_dir) / ("timing_helper.dylib" if sys.platform == "darwin" else "timing_helper.so")
    c_path.write_text(CUBIN_HELPER_C, encoding="utf-8")
    cc = os.environ.get("CC", "cc")
    subprocess.run([
        cc, "-std=c11", "-O2", "-shared", "-fPIC",
        f"-I{ROOT}", f"-I{ROOT / 'include'}", f"-I{ROOT / 'skl2' / 'compiler_c'}",
        str(c_path),
        str(ROOT / "skl2/compiler_c/skl2_lex.c"),
        str(ROOT / "skl2/compiler_c/sklc_isa_sm121.c"),
        str(ROOT / "skl2/compiler_c/sklc_elf.c"),
        str(ROOT / "src/spark_sha256.c"),
        "-lm", "-o", str(so_path),
    ], check=True)
    lib = ctypes.CDLL(str(so_path))
    lib.build_timing_cubin.argtypes = [ctypes.c_int, ctypes.c_uint32, ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_size_t)]
    lib.build_timing_cubin.restype = ctypes.c_int
    lib.free_timing_cubin.argtypes = [ctypes.c_void_p]
    return lib


def init_cuda():
    cu = ctypes.CDLL("libcuda.so.1")
    cu.cuInit.argtypes = [ctypes.c_uint]
    cu.cuDeviceGet.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int]
    cu.cuCtxCreate_v2.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_uint, ctypes.c_int]
    cu.cuModuleLoadData.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p]
    cu.cuModuleGetFunction.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_char_p]
    cu.cuModuleUnload.argtypes = [ctypes.c_void_p]
    cu.cuMemAlloc_v2.argtypes = [ctypes.POINTER(ctypes.c_uint64), ctypes.c_size_t]
    cu.cuMemFree_v2.argtypes = [ctypes.c_uint64]
    cu.cuMemsetD32_v2.argtypes = [ctypes.c_uint64, ctypes.c_uint, ctypes.c_size_t]
    cu.cuMemcpyDtoH_v2.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_size_t]
    cu.cuLaunchKernel.argtypes = [
        ctypes.c_void_p, ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
        ctypes.c_uint, ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ]
    assert cu.cuInit(0) == 0
    dev = ctypes.c_int()
    assert cu.cuDeviceGet(ctypes.byref(dev), 0) == 0
    ctx = ctypes.c_void_p()
    assert cu.cuCtxCreate_v2(ctypes.byref(ctx), 0, dev) == 0
    return cu


def run_u32(cu, helper, case_id, stall):
    ptr = ctypes.c_void_p()
    sz = ctypes.c_size_t()
    assert helper.build_timing_cubin(case_id, stall, ctypes.byref(ptr), ctypes.byref(sz)) == 0
    cubin = ctypes.string_at(ptr.value, sz.value)
    helper.free_timing_cubin(ptr)
    buf = ctypes.create_string_buffer(cubin, len(cubin))
    mod = ctypes.c_void_p()
    assert cu.cuModuleLoadData(ctypes.byref(mod), buf) == 0
    fn = ctypes.c_void_p()
    assert cu.cuModuleGetFunction(ctypes.byref(fn), mod, b"k") == 0
    dptr = ctypes.c_uint64()
    assert cu.cuMemAlloc_v2(ctypes.byref(dptr), 4) == 0
    assert cu.cuMemsetD32_v2(dptr, 0, 1) == 0
    p0 = ctypes.c_uint64(dptr.value)
    args = (ctypes.c_void_p * 1)(ctypes.addressof(p0))
    assert cu.cuLaunchKernel(fn, 1, 1, 1, 32, 1, 1, 0, None, args, None) == 0
    assert cu.cuCtxSynchronize() == 0
    host = (ctypes.c_uint32 * 1)()
    assert cu.cuMemcpyDtoH_v2(host, dptr, 4) == 0
    cu.cuMemFree_v2(dptr)
    cu.cuModuleUnload(mod)
    return int(host[0])


def fbits(v):
    return struct.unpack("<I", struct.pack("<f", v))[0]


def main():
    with tempfile.TemporaryDirectory() as tmp:
        helper = load_helper(tmp)
        cu = init_cuda()
        cases = [
            ("fp32->fp32 (FFMA->FFMA)", 0, 4, 4, fbits(7.0)),
            ("int32->int32 (IADD3->IADD3)", 1, 4, 5, 20),
            ("gen (IMAD->IADD3)", 2, 5, 5, 48),
            ("pred->SEL (ISETP->SEL)", 3, 5, 13, 111),
            ("pred->@Pg (ISETP->@P0 MOV)", 4, 13, 13, 111),
            ("int64 (IADD.64->IADD.64)", 5, 4, 8, 1),
            ("mma (HMMA.16816->FADD)", 6, 20, 28, fbits(17.0)),
        ]
        for name, cid, cliff, sched, expect in cases:
            short = run_u32(cu, helper, cid, cliff - 1)
            exact = run_u32(cu, helper, cid, cliff)
            safe = run_u32(cu, helper, cid, sched)
            assert short != expect, f"{name}: expected stale read at stall={cliff - 1}, got {short:#x}"
            assert exact == expect, f"{name}: expected pass at cliff stall={cliff}, got {exact:#x} != {expect:#x}"
            assert safe == expect, f"{name}: expected pass at scheduled stall={sched}, got {safe:#x} != {expect:#x}"
            print(f"PASS {name}: fails at stall={cliff - 1}, passes at cliff={cliff} and scheduled={sched}")
        print(f"PASS all {len(cases)} Blackwell sm_121a timing classes verified on hardware")


if __name__ == "__main__":
    main()
