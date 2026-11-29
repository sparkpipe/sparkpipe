import ctypes
import pathlib
import struct
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "skl2" / "compiler" / "sklc"))

import isa_sm121 as isa
from cubin_elf import KernelImage, build_cubin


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


def run_u32(cu, insns, regs=32):
    img = KernelImage("k", insns, [("out", "ptr", 8, 8)], regs, 32, 0, 0)
    cubin = build_cubin([img], arch="sm121")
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


def prologue():
    return [
        isa.encode_ldcu(4, isa.C0_GLOBAL_DESC, width=64, wr=0, stall=1),
        isa.encode_ldc(0, isa.C0_PARAM_BASE, width=64, wr=1, stall=1),
        isa.encode_nop(wait=0x3, stall=15),
    ]


def fbits(v):
    return struct.unpack("<I", struct.pack("<f", v))[0]


def main():
    cu = init_cuda()
    cases = [
        ("fp32->fp32 (FFMA->FFMA)", 4, 4, fbits(7.0), lambda st: prologue() + [
            isa.encode_mov_i(2, fbits(1.0), stall=15),
            isa.encode_mov_i(3, fbits(2.0), stall=15),
            isa.encode_mov_i(4, fbits(99.0), stall=15),
            isa.encode_ffma_r(4, 2, 3, 2, stall=st),
            isa.encode_ffma_r(5, 4, 3, 2, stall=15),
            isa.encode_stg(0, 5, ur_desc=4, width_bits=isa.STG_W_32, stall=15),
            isa.encode_exit(stall=5),
        ]),
        ("int32->int32 (IADD3->IADD3)", 4, 5, 20, lambda st: prologue() + [
            isa.encode_mov_i(2, 10, stall=15),
            isa.encode_mov_i(3, 5, stall=15),
            isa.encode_mov_i(4, 999, stall=15),
            isa.encode_iadd3_r(4, 2, 3, isa.RZ, stall=st),
            isa.encode_iadd3_r(5, 4, 3, isa.RZ, stall=15),
            isa.encode_stg(0, 5, ur_desc=4, width_bits=isa.STG_W_32, stall=15),
            isa.encode_exit(stall=5),
        ]),
        ("gen (IMAD->IADD3)", 5, 5, 48, lambda st: prologue() + [
            isa.encode_mov_i(2, 7, stall=15),
            isa.encode_mov_i(3, 6, stall=15),
            isa.encode_mov_i(4, 999, stall=15),
            isa.encode_imad_r(4, 2, 3, isa.RZ, stall=st),
            isa.encode_iadd3_r(5, 4, 3, isa.RZ, stall=15),
            isa.encode_stg(0, 5, ur_desc=4, width_bits=isa.STG_W_32, stall=15),
            isa.encode_exit(stall=5),
        ]),
        ("pred->SEL (ISETP->SEL)", 5, 13, 111, lambda st: prologue() + [
            isa.encode_mov_i(2, 10, stall=15),
            isa.encode_mov_i(3, 5, stall=15),
            isa.encode_mov_i(6, 111, stall=15),
            isa.encode_mov_i(7, 222, stall=15),
            isa.encode_isetp_r(0, 3, 2, isa.CMP_GT, unsigned=True, stall=15),
            isa.encode_isetp_r(0, 2, 3, isa.CMP_GT, unsigned=True, stall=st),
            isa.encode_sel_r(5, 6, 7, 0, stall=15),
            isa.encode_stg(0, 5, ur_desc=4, width_bits=isa.STG_W_32, stall=15),
            isa.encode_exit(stall=5),
        ]),
        ("pred->@Pg (ISETP->@P0 MOV)", 13, 13, 111, lambda st: prologue() + [
            isa.encode_mov_i(2, 10, stall=15),
            isa.encode_mov_i(3, 5, stall=15),
            isa.encode_mov_i(5, 222, stall=15),
            isa.encode_isetp_r(0, 3, 2, isa.CMP_GT, unsigned=True, stall=15),
            isa.encode_isetp_r(0, 2, 3, isa.CMP_GT, unsigned=True, stall=st),
            isa.encode_mov_i(5, 111, pred=0, stall=15),
            isa.encode_stg(0, 5, ur_desc=4, width_bits=isa.STG_W_32, stall=15),
            isa.encode_exit(stall=5),
        ]),
        ("int64 (IADD.64->IADD.64)", 4, 8, 1, lambda st: prologue() + [
            isa.encode_mov_i(2, 0xFFFFFFFF, stall=15),
            isa.encode_mov_i(3, 0, stall=15),
            isa.encode_mov_i(4, 1, stall=15),
            isa.encode_mov_i(5, 0, stall=15),
            isa.encode_mov_i(6, 0x1234, stall=15),
            isa.encode_mov_i(7, 0x5678, stall=15),
            isa.encode_iadd64(6, 2, 4, stall=st),
            isa.encode_iadd64(8, 6, 4, stall=15),
            isa.encode_stg(0, 9, ur_desc=4, width_bits=isa.STG_W_32, stall=15),
            isa.encode_exit(stall=5),
        ]),
        ("mma (HMMA.16816->FADD)", 20, 28, fbits(17.0), lambda st: prologue() + [
            isa.encode_mov_i(4, 0x3F803F80, stall=5), isa.encode_mov_i(5, 0x3F803F80, stall=5),
            isa.encode_mov_i(6, 0x3F803F80, stall=5), isa.encode_mov_i(7, 0x3F803F80, stall=5),
            isa.encode_mov_i(8, 0x3F803F80, stall=5), isa.encode_mov_i(9, 0x3F803F80, stall=5),
            isa.encode_mov_i(12, 0, stall=5), isa.encode_mov_i(13, 0, stall=5),
            isa.encode_mov_i(14, 0, stall=5), isa.encode_mov_i(15, 0, stall=15),
            isa.encode_hmma_16816_f32_bf16(12, 4, 8, 12, stall=min(st, 15)),
            *([isa.encode_nop(stall=st - 15)] if st > 15 else []),
            isa.encode_fadd_i(20, 12, 1.0, stall=15),
            isa.encode_stg(0, 20, ur_desc=4, width_bits=isa.STG_W_32, stall=15),
            isa.encode_exit(stall=5),
        ]),
    ]
    for name, cliff, sched, expect, maker in cases:
        short = run_u32(cu, maker(cliff - 1))
        exact = run_u32(cu, maker(cliff))
        safe = run_u32(cu, maker(sched))
        assert short != expect, f"{name}: expected stale read at stall={cliff - 1}, got {short:#x}"
        assert exact == expect, f"{name}: expected pass at cliff stall={cliff}, got {exact:#x} != {expect:#x}"
        assert safe == expect, f"{name}: expected pass at scheduled stall={sched}, got {safe:#x} != {expect:#x}"
        print(f"PASS {name}: fails at stall={cliff - 1}, passes at cliff={cliff} and scheduled={sched}")
    print(f"PASS all {len(cases)} Blackwell sm_121a timing classes verified on hardware")


if __name__ == "__main__":
    main()
