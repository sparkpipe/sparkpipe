#!/usr/bin/env python3
"""Tests for unified SKL2 `--arch metal` (MSL 3.1) and `--arch sm120` in sparkpipe."""
from __future__ import annotations

import hashlib
import os
import pathlib
import struct
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parent.parent
SKL2_DIR = ROOT / "skl2"
SKL2C_BIN = ROOT / "build" / "skl2c"
METAL_DYLIB = ROOT / "build" / "runtime_libs" / "libsparkpipe_device_metal.dylib"


def ensure_skl2c() -> pathlib.Path:
    if not SKL2C_BIN.exists():
        subprocess.run(["make", "-s", "build/skl2c"], cwd=ROOT, check=True)
    return SKL2C_BIN


def run_skl2c(args: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run([str(ensure_skl2c()), *args], cwd=ROOT, capture_output=True, text=True, check=False)


def parse_cubin_text(blob: bytes) -> dict[str, list[tuple[int, int]]]:
    assert blob[:4] == b"\x7fELF"
    shoff = struct.unpack_from("<Q", blob, 40)[0]
    shentsize, shnum, shstrndx = struct.unpack_from("<HHH", blob, 58)
    shdrs = [struct.unpack_from("<IIQQQQIIQQ", blob, shoff + i * shentsize) for i in range(shnum)]
    str_sh = shdrs[shstrndx]
    strtab = blob[str_sh[4] : str_sh[4] + str_sh[5]]

    def sname(noff: int) -> str:
        end = strtab.find(b"\x00", noff)
        return strtab[noff : (end if end >= 0 else len(strtab))].decode("utf-8")

    out: dict[str, list[tuple[int, int]]] = {}
    for sh in shdrs:
        nm = sname(sh[0])
        if nm.startswith(".text."):
            off, sz = sh[4], sh[5]
            out[nm[6:]] = [struct.unpack_from("<QQ", blob, off + p) for p in range(0, sz, 16)]
    return out


def test_sm120_arch_cluster_prefetch_and_gddr7_latency() -> None:
    src_ok = """
@cluster(8, 1, 1) kernel[128, 32] k_sm120_ok(global u32* src, global u32* dst, u32 n) {
    shared u32 sm[32];
    reg u32 tid = tid_x();
    prefetch_l2(ptr_add(src, tid, 4), 256);
    reg u32 v = 0;
    if (tid < n) {
        v = ldg32_stream(ptr_add(src, tid, 4));
    }
    if (tid < 32) {
        sts32(sm, tid, v);
    }
    cluster_sync();
    if (tid < n) {
        stg32(ptr_add(dst, tid, 4), v + lds32(sm, tid & 31));
    }
}
"""
    src_c16 = """
@cluster(16, 1, 1) kernel[64, 32] k_cluster16(global u32* out) {
    cluster_sync();
    if (tid_x() == 0) { stg32(out, 1); }
}
"""
    with tempfile.TemporaryDirectory(prefix="skl2-sm120-") as td:
        tdp = pathlib.Path(td)
        f_ok = tdp / "ok.skl2"
        f_ok.write_text(src_ok, encoding="utf-8")
        cub120 = tdp / "ok120.cubin"
        cub121 = tdp / "ok121.cubin"
        man120 = tdp / "ok120.manifest"
        r120 = run_skl2c(["--arch", "sm120", str(f_ok), "-o", str(cub120), "--manifest", str(man120)])
        assert r120.returncode == 0, r120.stderr
        r121 = run_skl2c(["--arch", "sm121", str(f_ok), "-o", str(cub121)])
        assert r121.returncode == 0, r121.stderr

        b120 = cub120.read_bytes()
        e_flags = struct.unpack_from("<I", b120, 48)[0]
        assert e_flags == 0x06007802, hex(e_flags)
        assert "flags --arch sm_120a" in man120.read_text(encoding="utf-8")

        ins120 = parse_cubin_text(b120)["k_sm120_ok"]
        ins121 = parse_cubin_text(cub121.read_bytes())["k_sm120_ok"]
        rz_ldg_120 = [lo for lo, _ in ins120 if (lo & 0xFFF) == 0x981 and ((lo >> 16) & 0xFF) == 0xFF]
        rz_ldg_121 = [lo for lo, _ in ins121 if (lo & 0xFFF) == 0x981 and ((lo >> 16) & 0xFF) == 0xFF]
        assert len(rz_ldg_120) == 2, f"expected 2 RZ L2 prefetch LDGs on sm120, got {len(rz_ldg_120)}"
        assert len(rz_ldg_121) == 0, f"expected 0 RZ L2 prefetch LDGs on sm121, got {len(rz_ldg_121)}"

        f_c16 = tdp / "c16.skl2"
        f_c16.write_text(src_c16, encoding="utf-8")
        rc120 = run_skl2c(["--arch", "sm120", str(f_c16), "--check"])
        assert rc120.returncode != 0 and "E_ATTR" in rc120.stderr, rc120.stderr
        rc121 = run_skl2c(["--arch", "sm121", str(f_c16), "--check"])
        assert rc121.returncode == 0, rc121.stderr


def test_metal_all_inference_and_train_units_compile_and_bundle() -> None:
    inf_files = sorted((SKL2_DIR / "kernels").glob("*.skl2"))
    trn_files = [p for p in sorted((SKL2_DIR / "train").glob("train_*.skl2")) if p.name != "train_stdlib.skl2"]
    assert len(inf_files) >= 26, len(inf_files)
    assert len(trn_files) == 7, len(trn_files)

    with tempfile.TemporaryDirectory(prefix="skl2-metal-all-") as td:
        tdp = pathlib.Path(td)
        for p in inf_files:
            out_m = tdp / f"{p.stem}.metal"
            out_mf = tdp / f"{p.stem}.manifest"
            r = run_skl2c(["--arch", "metal", str(p), "-o", str(out_m), "--manifest", str(out_mf)])
            assert r.returncode == 0, f"{p.name} failed:\n{r.stderr}"
            msl = out_m.read_text(encoding="utf-8")
            assert "#include <metal_stdlib>" in msl and "kernel void " in msl
            assert "flags --arch metal" in out_mf.read_text(encoding="utf-8")

        all_trn = sorted((SKL2_DIR / "train").glob("train_*.skl2"))
        trn_msl = tdp / "train_all.metal"
        trn_bnd = tdp / "train_all.skl2bin"
        trn_ch = tdp / "train_launch.h"
        trn_eh = tdp / "train_embedded.h"
        r_tb = run_skl2c([
            "--arch", "metal", *[str(p) for p in all_trn],
            "-o", str(trn_msl),
            "--emit-bundle", str(trn_bnd),
            "--emit-c-header", str(trn_ch),
            "--emit-header", str(trn_eh),
            "--prefix", "Skl2TrainMetal",
        ])
        assert r_tb.returncode == 0, r_tb.stderr
        raw = trn_bnd.read_bytes()
        assert raw[:8] == b"SKL2BIN\x00"
        ver, hbytes = struct.unpack_from("<II", raw, 8)
        assert ver == 2 and hbytes == 168
        arch = raw[16:32].split(b"\x00", 1)[0].decode("utf-8")
        assert arch == "metal", arch
        stored_sha = raw[112:144]
        zeroed = raw[:112] + (b"\x00" * 32) + raw[144:]
        assert hashlib.sha256(zeroed).digest() == stored_sha
        kcnt = struct.unpack_from("<I", raw, 144)[0]
        assert kcnt == 24, kcnt
        assert '#define SKL2_LAUNCH_ARCH "metal"' in trn_ch.read_text(encoding="utf-8")
        assert "kSkl2TrainMetalCubin" in trn_eh.read_text(encoding="utf-8")

        r_sm120_tr = run_skl2c(["--arch", "sm120", *[str(p) for p in all_trn], "--check"])
        assert r_sm120_tr.returncode == 0, r_sm120_tr.stderr


LIVE_METAL_HARNESS_C = r"""
#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "sparkpipe/spark_device.h"
#include "spark_megatron_skl2_bridge.h"
#include "custom_metal_launch.h"

typedef SparkDeviceBuffer SparkDeviceAllocation;
#define SPARK_DEVICE_SPACE_SHARED SPARK_DEVICE_SPACE_SHARED_COHERENT
static inline SparkStatus sp_alloc(SparkDeviceAllocation **out, SparkDeviceSpace sp, uint64_t bytes, const char *owner) {
    SparkDeviceBuffer *b = (SparkDeviceBuffer *)calloc(1u, sizeof(*b));
    SparkStatus st = SparkDeviceAllocate(b, sp, bytes, owner);
    *out = b;
    return st;
}
static inline void sp_free(SparkDeviceAllocation *b) { if (b) { (void)SparkDeviceFree(b); free(b); } }
static inline void *SparkDeviceHostPointer(const SparkDeviceAllocation *b) { return b->host; }
static inline SparkDeviceAddress SparkDeviceDeviceAddress(const SparkDeviceAllocation *b) { return b->device; }
static inline SparkStatus SparkDeviceQueueSynchronize(SparkDeviceQueue *q) { return SparkDeviceQueueWait(q, SPARK_DEVICE_WAIT_FOREVER); }
#define SparkDeviceAllocate sp_alloc
#define SparkDeviceRelease sp_free

static uint16_t f32_to_bf16(float x) {
    uint32_t u; memcpy(&u, &x, 4);
    return (uint16_t)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

static float bf16_to_f32(uint16_t b) {
    uint32_t u = ((uint32_t)b) << 16;
    float f; memcpy(&f, &u, 4);
    return f;
}

int main(int argc, char **argv) {
    assert(argc == 4);
    const char *train_bundle = argv[1];
    const char *custom_bundle = argv[2];
    const char *wrong_arch_bundle = argv[3];

    SparkDeviceConfiguration cfg; memset(&cfg, 0, sizeof(cfg));
    SparkStatus init_st = SparkDeviceInitialize(&cfg);
    if (init_st != SPARK_STATUS_OK) {
        fprintf(stderr, "SparkDeviceInitialize: %s\n", SparkDeviceLastError()->text);
        return 77;
    }
    SparkDeviceProperties props = *SparkDeviceGetProperties();
    assert(strcmp(props.backend, "metal") == 0);

    SparkDeviceLibrary *bad_lib = NULL;
    assert(SparkDeviceLibraryLoad(&bad_lib, wrong_arch_bundle, "bad_arch") == SPARK_STATUS_TARGET_MISMATCH);

    SparkDeviceQueue *q = NULL;
    assert(SparkDeviceQueueCreate(&q, "test_skl2_metal") == SPARK_STATUS_OK);

    Skl2Module cmod;
    SparkStatus cmod_st = Skl2ModuleLoad(&cmod, custom_bundle, "custom_metal");
    if (cmod_st != SPARK_STATUS_OK) {
        fprintf(stderr, "Skl2ModuleLoad(custom_metal) failed (%d): %s\n", (int)cmod_st, SparkDeviceLastError()->text);
        return 1;
    }
    SparkDeviceAllocation *ca = NULL, *cb = NULL, *cout = NULL, *cu64 = NULL;
    assert(SparkDeviceAllocate(&ca, SPARK_DEVICE_SPACE_SHARED, 16u * 16u * 2u, "ca") == SPARK_STATUS_OK);
    assert(SparkDeviceAllocate(&cb, SPARK_DEVICE_SPACE_SHARED, 8u * 16u * 2u, "cb") == SPARK_STATUS_OK);
    assert(SparkDeviceAllocate(&cout, SPARK_DEVICE_SPACE_SHARED, 16u * 8u * 4u, "cout") == SPARK_STATUS_OK);
    assert(SparkDeviceAllocate(&cu64, SPARK_DEVICE_SPACE_SHARED, 16u, "cu64") == SPARK_STATUS_OK);

    uint16_t *ha = (uint16_t *)SparkDeviceHostPointer(ca);
    uint16_t *hb = (uint16_t *)SparkDeviceHostPointer(cb);
    for (uint32_t r = 0; r < 16u; ++r)
        for (uint32_t k = 0; k < 16u; ++k)
            ha[r * 16u + k] = f32_to_bf16(0.125f * (float)((int)(r + k) - 10));
    for (uint32_t n = 0; n < 8u; ++n)
        for (uint32_t k = 0; k < 16u; ++k)
            hb[n * 16u + k] = f32_to_bf16(0.25f * (float)((int)(n * 2u + k) - 12));

    assert(Skl2Launch_test_hmma_ldsm_dyn_u64(
        q, &cmod, 1u, 1u, 1u, 256u, 0u,
        SparkDeviceDeviceAddress(ca), SparkDeviceDeviceAddress(cb),
        SparkDeviceDeviceAddress(cout), SparkDeviceDeviceAddress(cu64)) == SPARK_STATUS_OK);
    assert(SparkDeviceQueueSynchronize(q) == SPARK_STATUS_OK);

    float *hout = (float *)SparkDeviceHostPointer(cout);
    for (uint32_t r = 0; r < 16u; ++r) {
        for (uint32_t n = 0; n < 8u; ++n) {
            float ref = 2.5f;
            for (uint32_t k = 0; k < 16u; ++k)
                ref = fmaf(bf16_to_f32(ha[r * 16u + k]), bf16_to_f32(hb[n * 16u + k]), ref);
            assert(fabsf(hout[r * 8u + n] - ref) < 1e-3f);
        }
    }
    uint64_t *hu64 = (uint64_t *)SparkDeviceHostPointer(cu64);
    assert(hu64[0] == 32ull);
    assert(hu64[1] == 0x123456789ABCDEF0ull);
    Skl2ModuleUnload(&cmod);

    Skl2TrainBridge br;
    SparkStatus br_st = Skl2TrainBridgeOpen(&br, train_bundle);
    if (br_st != SPARK_STATUS_OK) {
        fprintf(stderr, "Skl2TrainBridgeOpen failed (%d): %s\n", (int)br_st, SparkDeviceLastError()->text);
        return 1;
    }

    uint32_t M = 32u, N = 48u, K = 64u;
    SparkDeviceAllocation *ga = NULL, *gb = NULL, *gc = NULL;
    assert(SparkDeviceAllocate(&ga, SPARK_DEVICE_SPACE_SHARED, M * K * 4u, "ga") == SPARK_STATUS_OK);
    assert(SparkDeviceAllocate(&gb, SPARK_DEVICE_SPACE_SHARED, N * K * 4u, "gb") == SPARK_STATUS_OK);
    assert(SparkDeviceAllocate(&gc, SPARK_DEVICE_SPACE_SHARED, M * N * 4u, "gc") == SPARK_STATUS_OK);
    float *fga = (float *)SparkDeviceHostPointer(ga), *fgb = (float *)SparkDeviceHostPointer(gb), *fgc = (float *)SparkDeviceHostPointer(gc);
    for (uint32_t i = 0; i < M * K; ++i) fga[i] = 0.05f * (float)((int)(i % 19u) - 9);
    for (uint32_t i = 0; i < N * K; ++i) fgb[i] = 0.04f * (float)((int)(i % 23u) - 11);
    Skl2TiledGemmF32Args tg = { SparkDeviceDeviceAddress(ga), SparkDeviceDeviceAddress(gb), SparkDeviceDeviceAddress(gc), M, N, K, 1.5f, 0.0f };
    assert(Skl2TrainLaunchTiledGemmF32(&br, q, 0u, 1u, &tg) == SPARK_STATUS_OK);
    assert(SparkDeviceQueueSynchronize(q) == SPARK_STATUS_OK);
    for (uint32_t r = 0; r < M; ++r) {
        for (uint32_t c = 0; c < N; ++c) {
            float acc = 0.0f;
            for (uint32_t k = 0; k < K; ++k) acc = fmaf(fga[r * K + k], fgb[c * K + k], acc);
            assert(fabsf(fgc[r * N + c] - 1.5f * acc) < 1e-4f);
        }
    }

    uint32_t CNT = 1029u;
    SparkDeviceAllocation *vx = NULL, *vy = NULL, *vz = NULL, *vsq = NULL;
    assert(SparkDeviceAllocate(&vx, SPARK_DEVICE_SPACE_SHARED, CNT * 4u, "vx") == SPARK_STATUS_OK);
    assert(SparkDeviceAllocate(&vy, SPARK_DEVICE_SPACE_SHARED, CNT * 4u, "vy") == SPARK_STATUS_OK);
    assert(SparkDeviceAllocate(&vz, SPARK_DEVICE_SPACE_SHARED, CNT * 4u, "vz") == SPARK_STATUS_OK);
    assert(SparkDeviceAllocate(&vsq, SPARK_DEVICE_SPACE_SHARED, 16u, "vsq") == SPARK_STATUS_OK);
    float *hx = (float *)SparkDeviceHostPointer(vx), *hy = (float *)SparkDeviceHostPointer(vy), *hz = (float *)SparkDeviceHostPointer(vz);
    for (uint32_t i = 0; i < CNT; ++i) { hx[i] = 0.1f * (float)((int)(i % 17u) - 8); hy[i] = 0.2f * (float)((int)(i % 13u) - 6); }
    assert(Skl2TrainLaunchVecAxpbyF32(&br, q, SparkDeviceDeviceAddress(vx), SparkDeviceDeviceAddress(vy), SparkDeviceDeviceAddress(vz), CNT, 2.0f, -0.5f) == SPARK_STATUS_OK);
    assert(Skl2TrainLaunchGradNormSqF32(&br, q, SparkDeviceDeviceAddress(vz), SparkDeviceDeviceAddress(vsq), CNT) == SPARK_STATUS_OK);
    assert(SparkDeviceQueueSynchronize(q) == SPARK_STATUS_OK);
    double ref_sq = 0.0;
    for (uint32_t i = 0; i < CNT; ++i) {
        float ex = 2.0f * hx[i] - 0.5f * hy[i];
        assert(fabsf(hz[i] - ex) < 1e-5f);
        ref_sq += (double)ex * (double)ex;
    }
    float got_sq = *(float *)SparkDeviceHostPointer(vsq);
    assert(fabsf(got_sq - (float)ref_sq) / (float)ref_sq < 1e-4f);

    uint32_t ER = 8u, ED = 64u, EV = 16u;
    SparkDeviceAllocation *etok = NULL, *edy = NULL, *edw = NULL;
    assert(SparkDeviceAllocate(&etok, SPARK_DEVICE_SPACE_SHARED, ER * 4u, "etok") == SPARK_STATUS_OK);
    assert(SparkDeviceAllocate(&edy, SPARK_DEVICE_SPACE_SHARED, ER * ED * 4u, "edy") == SPARK_STATUS_OK);
    assert(SparkDeviceAllocate(&edw, SPARK_DEVICE_SPACE_SHARED, EV * ED * 4u, "edw") == SPARK_STATUS_OK);
    uint32_t *htok = (uint32_t *)SparkDeviceHostPointer(etok);
    float *hedy = (float *)SparkDeviceHostPointer(edy), *hedw = (float *)SparkDeviceHostPointer(edw);
    uint32_t ids[8] = { 3u, 1u, 3u, 7u, 1u, 3u, 0u, 7u };
    memcpy(htok, ids, sizeof(ids));
    for (uint32_t i = 0; i < ER * ED; ++i) hedy[i] = 0.05f * (float)((int)(i % 21u) - 10);
    Skl2TokenEmbedBwdArgs eargs = { SparkDeviceDeviceAddress(etok), SparkDeviceDeviceAddress(edy), SparkDeviceDeviceAddress(edw), ER, ED, EV };
    assert(Skl2TrainLaunchTokenEmbedBwdF32(&br, q, &eargs) == SPARK_STATUS_OK);
    assert(SparkDeviceQueueSynchronize(q) == SPARK_STATUS_OK);
    for (uint32_t v = 0; v < EV; ++v) {
        for (uint32_t c = 0; c < ED; ++c) {
            float ex = 0.0f;
            for (uint32_t r = 0; r < ER; ++r) if (ids[r] == v) ex += hedy[r * ED + c];
            assert(fabsf(hedw[v * ED + c] - ex) < 1e-5f);
        }
    }

    uint32_t EXP = 2u, EN = 32u, EK = 16u, ET = 24u;
    SparkDeviceAllocation *qdy = NULL, *qdys = NULL, *qwt = NULL, *qwts = NULL, *qgo = NULL, *qdx = NULL;
    assert(SparkDeviceAllocate(&qdy, SPARK_DEVICE_SPACE_SHARED, ET * EN, "qdy") == SPARK_STATUS_OK);
    assert(SparkDeviceAllocate(&qdys, SPARK_DEVICE_SPACE_SHARED, ET, "qdys") == SPARK_STATUS_OK);
    assert(SparkDeviceAllocate(&qwt, SPARK_DEVICE_SPACE_SHARED, EXP * EK * EN, "qwt") == SPARK_STATUS_OK);
    assert(SparkDeviceAllocate(&qwts, SPARK_DEVICE_SPACE_SHARED, EXP * EK, "qwts") == SPARK_STATUS_OK);
    assert(SparkDeviceAllocate(&qgo, SPARK_DEVICE_SPACE_SHARED, (EXP + 1u) * 4u, "qgo") == SPARK_STATUS_OK);
    assert(SparkDeviceAllocate(&qdx, SPARK_DEVICE_SPACE_SHARED, ET * EK * 4u, "qdx") == SPARK_STATUS_OK);
    memset(SparkDeviceHostPointer(qdy), 0x38, ET * EN);
    memset(SparkDeviceHostPointer(qdys), 127, ET);
    memset(SparkDeviceHostPointer(qwt), 0x38, EXP * EK * EN);
    memset(SparkDeviceHostPointer(qwts), 127, EXP * EK);
    uint32_t *hgo = (uint32_t *)SparkDeviceHostPointer(qgo);
    hgo[0] = 0u; hgo[1] = 10u; hgo[2] = ET;
    Skl2GroupedMmaDesc gdesc = {
        SparkDeviceDeviceAddress(qdy), SparkDeviceDeviceAddress(qdys),
        SparkDeviceDeviceAddress(qwt), SparkDeviceDeviceAddress(qwts),
        SparkDeviceDeviceAddress(qgo), SparkDeviceDeviceAddress(qdx),
        EXP, EN, EK, ET, 1u
    };
    assert(Skl2TrainLaunchGroupedMoeBwdDx(&br, q, &gdesc) == SPARK_STATUS_OK);
    assert(SparkDeviceQueueSynchronize(q) == SPARK_STATUS_OK);
    float *hqdx = (float *)SparkDeviceHostPointer(qdx);
    for (uint32_t i = 0; i < ET * EK; ++i) assert(fabsf(hqdx[i] - 32.0f) < 1e-4f);

    SparkDeviceRelease(qdy); SparkDeviceRelease(qdys); SparkDeviceRelease(qwt); SparkDeviceRelease(qwts); SparkDeviceRelease(qgo); SparkDeviceRelease(qdx);
    SparkDeviceRelease(etok); SparkDeviceRelease(edy); SparkDeviceRelease(edw);
    SparkDeviceRelease(vx); SparkDeviceRelease(vy); SparkDeviceRelease(vz); SparkDeviceRelease(vsq);
    SparkDeviceRelease(ga); SparkDeviceRelease(gb); SparkDeviceRelease(gc);
    SparkDeviceRelease(ca); SparkDeviceRelease(cb); SparkDeviceRelease(cout); SparkDeviceRelease(cu64);
    Skl2TrainBridgeClose(&br);
    SparkDeviceQueueDestroy(q);
    SparkDeviceShutdown();
    printf("METAL_SKL2_HW_OK\n");
    return 0;
}
"""


def test_live_metal_gpu_execution() -> None:
    req_hw = os.environ.get("SKL2_REQUIRE_METAL_HW", "0") == "1"
    if sys.platform != "darwin":
        if req_hw:
            raise AssertionError("SKL2_REQUIRE_METAL_HW=1 on non-Darwin platform")
        return

    if not METAL_DYLIB.exists():
        res_mk = subprocess.run(["make", "-s", str(METAL_DYLIB.relative_to(ROOT))], cwd=ROOT, capture_output=True, text=True)
        if res_mk.returncode != 0 or not METAL_DYLIB.exists():
            if req_hw:
                raise AssertionError(f"failed to build {METAL_DYLIB}:\n{res_mk.stderr}")
            return

    custom_skl2 = """
kernel[32, 64] test_hmma_ldsm_dyn_u64(global u16* a_bf16, global u16* b_bf16, global f32* out_f32, global u64* out_u64) {
    shared u32 sm_a[128];
    shared u32 sm_b[64];
    reg u32 lane = lane_id();
    for (reg u32 i = lane; i < 128; i += 32) {
        sts32(sm_a, i, ldg32_persist(ptr_add(a_bf16, i, 4)));
    }
    for (reg u32 i = lane; i < 64; i += 32) {
        sts32(sm_b, i, ldg32_persist(ptr_add(b_bf16, i, 4)));
    }
    dyn_sts32(lane, f32_as_u32(2.5f));
    warpsync();
    reg u32 r_a = (lane & 15) * 32 + ((lane >> 4) << 4);
    reg u32x4 fa = ldsm_x4(smem_base(sm_a) + r_a);
    reg u32 r_b = (lane & 7) * 32 + (((lane >> 3) & 1) << 4);
    reg u32x2 fb = ldsm_x2(smem_base(sm_b) + r_b);
    reg f32 bias = dyn_lds32_f32(lane);
    reg f32x4 acc = pack_f32x4(bias, bias, bias, bias);
    acc = hmma16816_bf16(fa, fb, acc);
    reg u32 gid = lane >> 2;
    reg u32 c0 = (lane & 3) << 1;
    stg32(ptr_add(out_f32, gid * 8 + c0, 4), f32_as_u32(acc[0]));
    stg32(ptr_add(out_f32, gid * 8 + c0 + 1, 4), f32_as_u32(acc[1]));
    stg32(ptr_add(out_f32, (gid + 8) * 8 + c0, 4), f32_as_u32(acc[2]));
    stg32(ptr_add(out_f32, (gid + 8) * 8 + c0 + 1, 4), f32_as_u32(acc[3]));
    atomg_add_u64(out_u64, 1);
    if (lane == 0) {
        atomg_cas_u64(ptr_add(out_u64, 1, 8), 0, 0x123456789ABCDEF0);
    }
}
"""
    all_trn = sorted((SKL2_DIR / "train").glob("train_*.skl2"))
    (ROOT / "build").mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="skl2-metal-hw-", dir=ROOT / "build") as td:
        tdp = pathlib.Path(td)
        trn_bnd = tdp / "train.skl2bin"
        r1 = run_skl2c(["--arch", "metal", *[str(p) for p in all_trn], "--emit-bundle", str(trn_bnd)])
        assert r1.returncode == 0, r1.stderr

        c_skl2 = tdp / "custom.skl2"
        c_skl2.write_text(custom_skl2, encoding="utf-8")
        c_bnd = tdp / "custom.skl2bin"
        c_hdr = tdp / "custom_metal_launch.h"
        r2 = run_skl2c(["--arch", "metal", str(c_skl2), "--emit-bundle", str(c_bnd), "--emit-c-header", str(c_hdr)])
        assert r2.returncode == 0, r2.stderr

        bad_bnd = tdp / "wrong_arch.skl2bin"
        r3 = run_skl2c(["--arch", "sm120", str(c_skl2), "--emit-bundle", str(bad_bnd)])
        assert r3.returncode == 0, r3.stderr

        hc = tdp / "harness.c"
        hb = tdp / "harness"
        hc.write_text(LIVE_METAL_HARNESS_C, encoding="utf-8")
        cc = os.environ.get("CC", "cc")
        subprocess.run(
            [
                cc,
                "-std=c11",
                "-O2",
                "-Wall",
                "-Wextra",
                "-Werror",
                f"-I{ROOT / 'include'}",
                f"-I{SKL2_DIR / 'train'}",
                f"-I{tdp}",
                str(hc),
                str(SKL2_DIR / "train" / "spark_megatron_skl2_bridge.c"),
                str(METAL_DYLIB),
                f"-Wl,-rpath,{METAL_DYLIB.parent}",
                "-lm",
                "-o",
                str(hb),
            ],
            cwd=ROOT,
            check=True,
        )
        res = subprocess.run([str(hb), str(trn_bnd), str(c_bnd), str(bad_bnd)], cwd=ROOT, capture_output=True, text=True)
        if res.returncode != 0:
            if not req_hw and "no Metal device" in (res.stderr + res.stdout):
                return
            raise AssertionError(f"live Metal GPU harness failed ({res.returncode}):\nstdout={res.stdout}\nstderr={res.stderr}")
        assert "METAL_SKL2_HW_OK" in res.stdout


def main() -> int:
    test_sm120_arch_cluster_prefetch_and_gddr7_latency()
    test_metal_all_inference_and_train_units_compile_and_bundle()
    test_live_metal_gpu_execution()
    print("OK test_skl2_metal")
    return 0


if __name__ == "__main__":
    sys.exit(main())
