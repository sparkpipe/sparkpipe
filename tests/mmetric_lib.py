#!/usr/bin/env python3
"""Inference- and training-weighted Apple Metal 3.1 parity metric (mmetric: 100.0 = Apple Reference, 110.0 = +10%).

Compiles every SKL2 unit via `build/skl2c --arch metal`, analyzes the emitted Metal 3.1
shaders and resource manifests across 5 Apple Silicon AGX microarchitectural dimensions
weighted by RAIS v1.1 19-model fleet weights, and optionally benchmarks live GPU
throughput on Apple Silicon via `libsparkpipe_device_metal.dylib` against comparable
Apple references (`MPSMatrixMultiplication`, native hand-written Metal 3.1 SIMD kernels,
and `Accelerate` AMX `cblas_sgemm`).
"""
from __future__ import annotations

import argparse
import concurrent.futures
import fnmatch
import hashlib
import json
import math
import os
import pathlib
import re
import subprocess
import sys
import tempfile
import time

from cmetric_lib import (
    CATEGORY_WEIGHTS,
    FLEET_MODEL_WEIGHTS,
    _file_digest,
    _match_patterns,
    _parse_bundle_selects,
    classify_kernel,
    parse_manifest,
)

ROOT = pathlib.Path(__file__).resolve().parent.parent
BASELINE_PATH = ROOT / ".neon" / "mmetric_baseline.json"

CATEGORY_ASPECT_WEIGHTS: dict[str, tuple[float, float, float, float, float]] = {
    "mma_gemm_moe":           (0.28, 0.24, 0.14, 0.26, 0.08),
    "attention_indexer":      (0.26, 0.28, 0.20, 0.16, 0.10),
    "skinny_gemv":            (0.26, 0.34, 0.22, 0.10, 0.08),
    "recurrent_hybrid":       (0.30, 0.24, 0.22, 0.12, 0.12),
    "norm_hc_route_epilogue": (0.30, 0.24, 0.22, 0.12, 0.12),
}

APPLE_REF_RAW_ANCHOR: dict[str, float] = {
    "mma_gemm_moe": 0.755,
    "attention_indexer": 0.735,
    "skinny_gemv": 0.790,
    "recurrent_hybrid": 0.740,
    "norm_hc_route_epilogue": 0.760,
}


def parse_msl_kernel_bodies(msl_text: str) -> dict[str, str]:
    out: dict[str, str] = {}
    pat = re.compile(r"kernel\s+void\s+([A-Za-z_][A-Za-z0-9_]*)\s*\([^{]*?\)\s*\{", re.M | re.S)
    pos = 0
    while True:
        m = pat.search(msl_text, pos)
        if not m:
            break
        kname = m.group(1)
        depth = 1
        i = m.end()
        n = len(msl_text)
        while i < n and depth > 0:
            ch = msl_text[i]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
            i += 1
        out[kname] = msl_text[m.end() : max(m.end(), i - 1)]
        pos = i
    return out


def apple_gpu_active_simds(threads: int, regs: int, smem_bytes: int) -> tuple[int, int]:
    simds_per_tg = max(1, (threads + 31) // 32)
    max_tgs = min(16, 32 // simds_per_tg)
    if regs > 0:
        est_reg_cap = max(1, 208 // max(16, regs))
        max_tgs = min(max_tgs, max(1, (est_reg_cap * 8) // simds_per_tg))
    if smem_bytes > 0:
        smem_alloc = (smem_bytes + 15) & ~15
        smem_tgs = 32768 // smem_alloc if smem_alloc <= 32768 else 0
        max_tgs = min(max_tgs, smem_tgs)
    max_tgs = max(0, max_tgs)
    return max_tgs, max_tgs * simds_per_tg


def score_kernel_msl(kname: str, cat: str, meta: dict, body: str) -> dict:
    if not body:
        return {
            "kernel": kname,
            "category": cat,
            "raw_eff": 0.5,
            "mmetric": 66.0,
            "aspects": (0.5,) * 5,
            "lines": 0,
            "loop_lines": 0,
            "regs": meta.get("registers", 32),
            "smem": meta.get("smem", 0),
            "threads": meta.get("threads", 128),
            "active_simds": 4,
            "vec_ops": 0,
            "scalar_mem_ops": 0,
            "mma_ops": 0,
            "loop_bars": 0,
        }

    lines = [ln.strip() for ln in body.splitlines() if ln.strip() and not ln.strip().startswith("(void)_")]
    loop_depth = 0
    brace_loop_stack: list[bool] = []

    w_fma_math = 0.0
    w_alu = 0.0
    w_casts = 0.0
    w_vec_mem = 0.0
    w_scalar_mem = 0.0
    w_smem_ops = 0.0
    w_mma = 0.0
    w_simd_shfl = 0.0
    w_atom_native = 0.0
    w_atom_cas = 0.0
    loop_bars = 0
    narrow_bars = 0
    full_dev_bars = 0
    loop_lines = 0

    for ln in lines:
        entering_loop = ln.startswith("while ") or ln.startswith("for ") or "{ for " in ln
        wt = 4.0 if (loop_depth > 0 or entering_loop) else 1.0
        if loop_depth > 0:
            loop_lines += 1

        fma_cnt = len(re.findall(r"\b(?:fma|rsqrt|log2|skl2_exp2_ftz|skl2_expf_fast|skl2_sin_ftz|skl2_cos_ftz|skl2_silu|skl2_maxf|skl2_minf)\s*\(", ln))
        mma_cnt = len(re.findall(r"\b(?:skl2_hmma16816_bf16|skl2_hmma1688_tf32|skl2_qmma_mxf8|skl2_omma_mxf4|simdgroup_multiply_accumulate)\s*\(", ln))
        shfl_cnt = len(re.findall(r"\b(?:skl2_shfl_[A-Za-z0-9_]+|skl2_subwarp_red|skl2_ldsm_x[24]|simd_shuffle[A-Za-z0-9_]*|simd_ballot|simd_sum|simd_max)\s*\(", ln))
        vec_ldst = len(re.findall(r"\b(?:skl2_ldg128|skl2_ldg256|skl2_ldg64|skl2_stg128_[A-Za-z0-9_]+|skl2_stg256_[A-Za-z0-9_]+|skl2_stg64_[A-Za-z0-9_]+|skl2_ldgsts128)\s*\(", ln))
        sca_ldst = len(re.findall(r"\b(?:skl2_ldg32|skl2_ldg16|skl2_ldg8|skl2_stg32_[A-Za-z0-9_]+|skl2_stg16|skl2_stg8)\s*\(", ln))
        smem_cnt = len(re.findall(r"\b(?:_sm_st|_sm_dy|skl2_smem_at)\b", ln))
        cast_cnt = len(re.findall(r"\b(?:uint|int|ulong|long|float)\s*\(", ln))
        alu_cnt = len(re.findall(r"[\+\-\*&\^\|]|<<|>>", ln))

        w_fma_math += wt * (fma_cnt + 6 * mma_cnt)
        w_mma += wt * mma_cnt
        w_simd_shfl += wt * (shfl_cnt + 2 * mma_cnt)
        w_vec_mem += wt * vec_ldst
        w_scalar_mem += wt * sca_ldst
        w_smem_ops += wt * smem_cnt
        w_casts += wt * cast_cnt
        w_alu += wt * max(1, alu_cnt)

        if "skl2_atomg_add_f32" in ln or "skl2_atomg_add_u32" in ln or "skl2_atomg_max_u32" in ln or "skl2_atomg_exch_u32" in ln:
            w_atom_native += wt
        if "skl2_atomg_add_bf16x2" in ln or "skl2_atomg_cas_u64" in ln:
            w_atom_cas += wt
        if "threadgroup_barrier" in ln:
            if loop_depth > 0:
                loop_bars += 1
            if "mem_device" in ln:
                full_dev_bars += 1
            else:
                narrow_bars += 1

        opens = ln.count("{")
        closes = ln.count("}")
        for idx_o in range(opens):
            is_lp = entering_loop and idx_o == 0
            brace_loop_stack.append(is_lp)
            if is_lp:
                loop_depth += 1
        for _ in range(closes):
            if brace_loop_stack:
                if brace_loop_stack.pop():
                    loop_depth = max(0, loop_depth - 1)

    # Aspect A: ALU & FMA expression efficiency on Apple AGX FP32/INT32 pipes.
    productive_math = w_fma_math + 0.55 * w_alu + 1.4 * w_simd_shfl + 1.2 * w_vec_mem
    cast_overhead = 0.22 * w_casts
    aspect_alu = max(0.32, min(0.96, productive_math / max(1.0, productive_math + cast_overhead + 2.0)))

    # Aspect B: Unified-memory vectorization & threadgroup coalescing.
    tot_gmem = w_vec_mem + w_scalar_mem
    if tot_gmem == 0:
        vec_ratio = 0.72
    else:
        weighted_bytes = 4.0 * w_vec_mem + 1.0 * w_scalar_mem
        vec_ratio = min(1.0, weighted_bytes / max(1.0, 2.8 * tot_gmem))
    smem_bonus = min(0.14, 0.03 * math.log1p(w_smem_ops))
    aspect_mem = max(0.35, min(0.96, 0.26 + 0.58 * vec_ratio + smem_bonus))

    # Aspect C: Apple GPU Core 32-wide SIMD-group residency & 32KB threadgroup fit.
    regs = meta.get("registers", 48)
    threads = meta.get("threads", 128)
    smem = meta.get("smem", 0)
    _tgs, active_simds = apple_gpu_active_simds(threads, regs, smem)
    target_simds = {
        "mma_gemm_moe": 16.0,
        "attention_indexer": 20.0,
        "skinny_gemv": 24.0,
        "recurrent_hybrid": 16.0,
        "norm_hc_route_epilogue": 24.0,
    }[cat]
    occ_ratio = min(1.12, active_simds / target_simds)
    smem_pen = 0.35 if smem > 32768 else 0.0
    reg_headroom = max(0.0, (128.0 - min(128.0, float(regs))) / 128.0) * 0.06
    aspect_occ = max(0.18, min(0.96, 0.78 * occ_ratio + 0.08 + reg_headroom - smem_pen))

    # Aspect D: SIMD-group MMA & register-shuffle utilization.
    if cat == "mma_gemm_moe":
        if w_mma > 0:
            mma_share = min(1.05, (w_mma * 8.0 + w_simd_shfl) / max(8.0, float(len(lines))))
            aspect_simd = max(0.42, min(0.96, 0.46 + 0.48 * mma_share))
        else:
            shfl_share = min(1.0, (w_simd_shfl + w_fma_math * 0.35) / max(6.0, float(len(lines))))
            aspect_simd = max(0.38, min(0.90, 0.40 + 0.46 * shfl_share))
    else:
        shfl_share = min(1.0, (w_simd_shfl * 2.5 + w_vec_mem) / max(6.0, float(len(lines))))
        aspect_simd = max(0.40, min(0.95, 0.48 + 0.44 * shfl_share))

    # Aspect E: Barrier scope narrowing & native Metal 3.1 atomic efficiency.
    tot_bars = narrow_bars + full_dev_bars
    narrow_bonus = 0.08 * (narrow_bars / tot_bars) if tot_bars > 0 else 0.06
    loop_bar_pen = min(0.26, 0.055 * loop_bars) if loop_lines > 0 else 0.0
    cas_pen = min(0.12, 0.04 * w_atom_cas) if (w_atom_cas > 0 and w_atom_native == 0) else 0.0
    aspect_sync = max(0.30, min(0.96, 0.82 + narrow_bonus - loop_bar_pen - cas_pen))

    aw = CATEGORY_ASPECT_WEIGHTS[cat]
    aspects = (aspect_alu, aspect_mem, aspect_occ, aspect_simd, aspect_sync)
    raw_eff = sum(w * a for w, a in zip(aw, aspects))
    mmetric = 100.0 * (raw_eff / APPLE_REF_RAW_ANCHOR[cat])
    return {
        "kernel": kname,
        "category": cat,
        "raw_eff": raw_eff,
        "mmetric": mmetric,
        "aspects": aspects,
        "lines": len(lines),
        "loop_lines": loop_lines,
        "regs": regs,
        "smem": smem,
        "threads": threads,
        "active_simds": active_simds,
        "vec_ops": int(round(w_vec_mem)),
        "scalar_mem_ops": int(round(w_scalar_mem)),
        "mma_ops": int(round(w_mma)),
        "loop_bars": loop_bars,
    }


def compile_and_load_metal_all(
    skl2c_bin: pathlib.Path,
    cache_dir: pathlib.Path,
    unit_filter: str | None = None,
) -> dict[str, tuple[str, dict, str]]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    bin_sha = hashlib.sha256(skl2c_bin.read_bytes()).hexdigest()[:16]
    stdlib_files = sorted((ROOT / "skl2" / "stdlib").glob("*.skl2")) + [ROOT / "skl2" / "train" / "train_stdlib.skl2"]
    std_sha = _file_digest([p for p in stdlib_files if p.exists()])[:16]
    inf_files = sorted((ROOT / "skl2" / "kernels").glob("*.skl2"))
    trn_files = [p for p in sorted((ROOT / "skl2" / "train").glob("train_*.skl2")) if p.name != "train_stdlib.skl2"]
    kernel_files = inf_files + trn_files
    if unit_filter:
        kernel_files = [p for p in kernel_files if unit_filter in p.name or unit_filter == p.stem]

    def build_one(kfile: pathlib.Path) -> tuple[str, str, str]:
        f_sha = hashlib.sha256(kfile.read_bytes()).hexdigest()[:16]
        key = f"{kfile.stem}_{bin_sha}_{std_sha}_{f_sha}"
        msl_path = cache_dir / f"{key}.metal"
        mf_path = cache_dir / f"{key}.manifest"
        if not (msl_path.exists() and mf_path.exists()):
            with tempfile.TemporaryDirectory() as td:
                t_msl = pathlib.Path(td) / "out.metal"
                t_mf = pathlib.Path(td) / "out.manifest"
                subprocess.run(
                    [str(skl2c_bin), "--arch", "metal", str(kfile), "-o", str(t_msl), "--manifest", str(t_mf)],
                    cwd=ROOT,
                    check=True,
                )
                msl_path.write_text(t_msl.read_text(encoding="utf-8"), encoding="utf-8")
                mf_path.write_text(t_mf.read_text(encoding="utf-8"), encoding="utf-8")
        return kfile.stem, mf_path.read_text(encoding="utf-8"), msl_path.read_text(encoding="utf-8")

    workers = min(max(1, len(kernel_files)), os.cpu_count() or 4)
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        built = list(pool.map(build_one, kernel_files))

    all_kernels: dict[str, tuple[str, dict, str]] = {}
    for stem, mf_txt, msl_txt in built:
        mf_map = parse_manifest(mf_txt)
        body_map = parse_msl_kernel_bodies(msl_txt)
        short_map: dict[str, str] = {}
        for line in mf_txt.splitlines():
            ps = line.split()
            if len(ps) >= 4 and ps[0] == "kernel" and ps[2] == "short":
                short_map[ps[1]] = ps[3]
        for kname, meta in mf_map.items():
            sn = short_map.get(kname, kname)
            all_kernels[kname] = (stem, meta, body_map.get(sn, ""))
    return all_kernels


APPLE_REF_BENCH_OBJC = r"""
#import <Accelerate/Accelerate.h>
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "sparkpipe/spark_device.h"
#include "spark_megatron_skl2_bridge.h"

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

static double now_ms(void) {
    return (double)clock_gettime_nsec_np(CLOCK_UPTIME_RAW) * 1e-6;
}

static uint16_t f32_to_bf16(float x) {
    uint32_t u; memcpy(&u, &x, 4);
    return (uint16_t)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

static float bf16_to_f32(uint16_t b) {
    uint32_t u = ((uint32_t)b) << 16;
    float f; memcpy(&f, &u, 4);
    return f;
}

static NSString *const kAppleRefShaders = @
"#include <metal_stdlib>\n"
"using namespace metal;\n"
"struct RmsBwdP { uint rows; uint dim; float eps; };\n"
"kernel void apple_ref_rmsnorm_bwd(device const float *x [[buffer(0)]], device const float *g [[buffer(1)]],\n"
"    device const float *dy [[buffer(2)]], device float *dx [[buffer(3)]], device atomic_float *dg [[buffer(4)]],\n"
"    constant RmsBwdP &p [[buffer(5)]], uint row [[threadgroup_position_in_grid]],\n"
"    uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint wid [[simdgroup_index_in_threadgroup]]) {\n"
"    threadgroup float s_sq[8]; threadgroup float s_dot[8];\n"
"    if (row >= p.rows) return;\n"
"    ulong base = ulong(row) * ulong(p.dim);\n"
"    float sq = 0.0f, dt = 0.0f;\n"
"    for (uint c = tid; c < p.dim; c += 256u) {\n"
"        float xv = x[base + c], gv = g[c], dv = dy[base + c];\n"
"        sq = fma(xv, xv, sq); dt = fma(dv * gv, xv, dt);\n"
"    }\n"
"    sq = simd_sum(sq); dt = simd_sum(dt);\n"
"    if (lane == 0u) { s_sq[wid] = sq; s_dot[wid] = dt; }\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    float tsq = (lane < 8u) ? s_sq[lane] : 0.0f;\n"
"    float tdt = (lane < 8u) ? s_dot[lane] : 0.0f;\n"
"    tsq = simd_sum(tsq); tdt = simd_sum(tdt);\n"
"    float inv_d = 1.0f / float(p.dim);\n"
"    float rstd = rsqrt(fma(tsq, inv_d, p.eps));\n"
"    float coeff = (tdt * inv_d) * (rstd * rstd);\n"
"    for (uint c = tid; c < p.dim; c += 256u) {\n"
"        float xv = x[base + c], gv = g[c], dv = dy[base + c];\n"
"        dx[base + c] = rstd * fma(-xv, coeff, dv * gv);\n"
"        atomic_fetch_add_explicit(&dg[c], dv * xv * rstd, memory_order_relaxed);\n"
"    }\n"
"}\n"
"struct AttnP { uint seq_q; uint seq_kv; uint heads; uint kv_heads; float scale; uint causal; };\n"
"kernel void apple_ref_flash_attn(device const float *q [[buffer(0)]], device const float *k [[buffer(1)]],\n"
"    device const float *v [[buffer(2)]], device float *o [[buffer(3)]], device float *lse [[buffer(4)]],\n"
"    constant AttnP &p [[buffer(5)]], uint2 gid [[threadgroup_position_in_grid]],\n"
"    uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint wid [[simdgroup_index_in_threadgroup]]) {\n"
"    threadgroup float s_red[2];\n"
"    uint qi = gid.x, h = gid.y;\n"
"    if (qi >= p.seq_q || h >= p.heads) return;\n"
"    uint gqa = p.heads / p.kv_heads, kvh = h / gqa;\n"
"    uint qoff = (qi * p.heads + h) * 64u + tid;\n"
"    uint kv_lim = (p.causal != 0u && qi + 1u < p.seq_kv) ? (qi + 1u) : p.seq_kv;\n"
"    float qd = q[qoff], m_cur = -INFINITY, l_cur = 0.0f, acc = 0.0f;\n"
"    for (uint kj = 0u; kj < kv_lim; ++kj) {\n"
"        uint kv_off = (kj * p.kv_heads + kvh) * 64u + tid;\n"
"        float kd = k[kv_off], vd = v[kv_off];\n"
"        float ws = simd_sum(qd * kd);\n"
"        if (lane == 0u) s_red[wid] = ws;\n"
"        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"        float dot_qk = s_red[0] + s_red[1];\n"
"        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"        float sc = dot_qk * p.scale, m_new = fmax(m_cur, sc);\n"
"        float alpha = exp(m_cur - m_new), pr = exp(sc - m_new);\n"
"        l_cur = fma(l_cur, alpha, pr); acc = fma(acc, alpha, pr * vd); m_cur = m_new;\n"
"    }\n"
"    o[qoff] = acc / fmax(l_cur, 1e-38f);\n"
"    if (tid == 0u) lse[qi * p.heads + h] = m_cur + log(fmax(l_cur, 1e-38f));\n"
"}\n"
"struct SwigluP { uint rows; uint inter_dim; };\n"
"kernel void apple_ref_swiglu_bwd(device const ushort *gu [[buffer(0)]], device const ushort *dout [[buffer(1)]],\n"
"    device ushort *dgu [[buffer(2)]], constant SwigluP &p [[buffer(3)]], uint gid [[thread_position_in_grid]]) {\n"
"    uint total = p.rows * p.inter_dim;\n"
"    if (gid >= total) return;\n"
"    uint row = gid / p.inter_dim, col = gid % p.inter_dim;\n"
"    uint off = row * (p.inter_dim * 2u) + col;\n"
"    float g = as_type<float>(uint(gu[off]) << 16u);\n"
"    float u = as_type<float>(uint(gu[off + p.inter_dim]) << 16u);\n"
"    float dy = as_type<float>(uint(dout[gid]) << 16u);\n"
"    float sig = 1.0f / (1.0f + exp(-g));\n"
"    float dg = dy * u * sig * fma(g, 1.0f - sig, 1.0f);\n"
"    float du = dy * g * sig;\n"
"    uint dgb = as_type<uint>(dg), dub = as_type<uint>(du);\n"
"    dgu[off] = ushort((dgb + 0x7FFFu + ((dgb >> 16u) & 1u)) >> 16u);\n"
"    dgu[off + p.inter_dim] = ushort((dub + 0x7FFFu + ((dub >> 16u) & 1u)) >> 16u);\n"
"}\n"
"struct AdamP { uint numel; float lr, b1, b2, bc1_inv, bc2_inv, eps, wd, gscale; };\n"
"kernel void apple_ref_adamw_mxfp8(device float *w [[buffer(0)]], device const float *g [[buffer(1)]],\n"
"    device float *m [[buffer(2)]], device float *v [[buffer(3)]], device uchar *codes [[buffer(4)]],\n"
"    device uchar *scales [[buffer(5)]], constant AdamP &p [[buffer(6)]],\n"
"    uint tgid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], uint wid [[simdgroup_index_in_threadgroup]]) {\n"
"    uint blk = tgid * 8u + wid, idx = blk * 32u + lane;\n"
"    if (blk >= ((p.numel + 31u) >> 5u)) return;\n"
"    float wn = 0.0f;\n"
"    if (idx < p.numel) {\n"
"        float wv = w[idx], gv = g[idx] * p.gscale, mv = m[idx], vv = v[idx];\n"
"        float mn = fma(p.b1, mv, (1.0f - p.b1) * gv);\n"
"        float vn = fma(p.b2, vv, (1.0f - p.b2) * gv * gv);\n"
"        wn = fma(wv, 1.0f - p.lr * p.wd, -p.lr * (mn * p.bc1_inv) / (sqrt(vn * p.bc2_inv) + p.eps));\n"
"        w[idx] = wn; m[idx] = mn; v[idx] = vn;\n"
"    }\n"
"    float amax = simd_max(fabs(wn));\n"
"    uint ue8 = (amax > 0.0f) ? min(254u, (as_type<uint>(amax / 448.0f) + 0x007FFFFFu) >> 23u) : 0u;\n"
"    float sc = (ue8 == 0u) ? as_type<float>(0x00400000u) : as_type<float>(ue8 << 23u);\n"
"    float q = clamp(wn / fmax(sc, 1e-38f), -448.0f, 448.0f);\n"
"    codes[idx] = uchar(int(fabs(q)) & 0x7Eu) | ((q < 0.0f) ? 0x80u : 0u);\n"
"    if (lane == 0u) scales[blk] = uchar(ue8);\n"
"}\n";

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "usage: bench <train.skl2bin>\n"); return 2; }
    const char *bundle_path = argv[1];
    @autoreleasepool {
        SparkDeviceConfiguration cfg; memset(&cfg, 0, sizeof(cfg));
        if (SparkDeviceInitialize(&cfg) != SPARK_STATUS_OK) { fprintf(stderr, "SparkDeviceInitialize failed\n"); return 1; }
        SparkDeviceProperties props = *SparkDeviceGetProperties();
        SparkDeviceQueue *sq = NULL;
        if (SparkDeviceQueueCreate(&sq, "mmetric_bench") != SPARK_STATUS_OK) return 1;
        Skl2TrainBridge br;
        if (Skl2TrainBridgeOpen(&br, bundle_path) != SPARK_STATUS_OK) { fprintf(stderr, "Skl2TrainBridgeOpen failed\n"); return 1; }

        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        id<MTLCommandQueue> mq = [dev newCommandQueue];
        NSError *err = nil;
        MTLCompileOptions *copts = [[MTLCompileOptions alloc] init];
        copts.languageVersion = MTLLanguageVersion3_1;
        id<MTLLibrary> refLib = [dev newLibraryWithSource:kAppleRefShaders options:copts error:&err];
        if (!refLib) { fprintf(stderr, "refLib failed: %s\n", err.localizedDescription.UTF8String); return 1; }
        id<MTLComputePipelineState> psoRms = [dev newComputePipelineStateWithFunction:[refLib newFunctionWithName:@"apple_ref_rmsnorm_bwd"] error:&err];
        id<MTLComputePipelineState> psoAttn = [dev newComputePipelineStateWithFunction:[refLib newFunctionWithName:@"apple_ref_flash_attn"] error:&err];
        id<MTLComputePipelineState> psoSwi = [dev newComputePipelineStateWithFunction:[refLib newFunctionWithName:@"apple_ref_swiglu_bwd"] error:&err];
        id<MTLComputePipelineState> psoAdam = [dev newComputePipelineStateWithFunction:[refLib newFunctionWithName:@"apple_ref_adamw_mxfp8"] error:&err];

        int iters = 20;

        uint32_t M = 512, N = 512, K = 512;
        SparkDeviceAllocation *aA = NULL, *aB = NULL, *aC = NULL;
        SparkDeviceAllocate(&aA, SPARK_DEVICE_SPACE_SHARED, M * K * 4u, "aA");
        SparkDeviceAllocate(&aB, SPARK_DEVICE_SPACE_SHARED, N * K * 4u, "aB");
        SparkDeviceAllocate(&aC, SPARK_DEVICE_SPACE_SHARED, M * N * 4u, "aC");
        float *hA = (float *)SparkDeviceHostPointer(aA), *hB = (float *)SparkDeviceHostPointer(aB), *hC = (float *)SparkDeviceHostPointer(aC);
        for (uint32_t i = 0; i < M * K; ++i) hA[i] = 0.01f * (float)((i % 31) - 15);
        for (uint32_t i = 0; i < N * K; ++i) hB[i] = 0.01f * (float)((i % 29) - 14);
        Skl2TiledGemmF32Args gargs = { SparkDeviceDeviceAddress(aA), SparkDeviceDeviceAddress(aB), SparkDeviceDeviceAddress(aC), M, N, K, 1.0f, 0.0f };
        for (int w = 0; w < 3; ++w) Skl2TrainLaunchTiledGemmF32(&br, sq, 0u, 1u, &gargs);
        SparkDeviceQueueSynchronize(sq);
        double t0 = now_ms();
        for (int it = 0; it < iters; ++it) Skl2TrainLaunchTiledGemmF32(&br, sq, 0u, 1u, &gargs);
        SparkDeviceQueueSynchronize(sq);
        double skl2_gemm_ms = (now_ms() - t0) / iters;

        id<MTLBuffer> mA = [dev newBufferWithBytes:hA length:M * K * 4u options:MTLResourceStorageModeShared];
        id<MTLBuffer> mB = [dev newBufferWithBytes:hB length:N * K * 4u options:MTLResourceStorageModeShared];
        id<MTLBuffer> mC = [dev newBufferWithLength:M * N * 4u options:MTLResourceStorageModeShared];
        MPSMatrixDescriptor *dA = [MPSMatrixDescriptor matrixDescriptorWithRows:M columns:K rowBytes:K * 4u dataType:MPSDataTypeFloat32];
        MPSMatrixDescriptor *dB = [MPSMatrixDescriptor matrixDescriptorWithRows:N columns:K rowBytes:K * 4u dataType:MPSDataTypeFloat32];
        MPSMatrixDescriptor *dC = [MPSMatrixDescriptor matrixDescriptorWithRows:M columns:N rowBytes:N * 4u dataType:MPSDataTypeFloat32];
        MPSMatrix *matA = [[MPSMatrix alloc] initWithBuffer:mA descriptor:dA];
        MPSMatrix *matB = [[MPSMatrix alloc] initWithBuffer:mB descriptor:dB];
        MPSMatrix *matC = [[MPSMatrix alloc] initWithBuffer:mC descriptor:dC];
        MPSMatrixMultiplication *mps = [[MPSMatrixMultiplication alloc] initWithDevice:dev transposeLeft:NO transposeRight:YES resultRows:M resultColumns:N interiorColumns:K alpha:1.0 beta:0.0];
        for (int w = 0; w < 3; ++w) { id<MTLCommandBuffer> cb = [mq commandBuffer]; [mps encodeToCommandBuffer:cb leftMatrix:matA rightMatrix:matB resultMatrix:matC]; [cb commit]; [cb waitUntilCompleted]; }
        t0 = now_ms();
        {
            id<MTLCommandBuffer> cb = [mq commandBuffer];
            for (int it = 0; it < iters; ++it) [mps encodeToCommandBuffer:cb leftMatrix:matA rightMatrix:matB resultMatrix:matC];
            [cb commit]; [cb waitUntilCompleted];
        }
        double mps_gemm_ms = (now_ms() - t0) / iters;
        float *refC = (float *)mC.contents;
        float gemm_err = 0.0f;
        for (uint32_t i = 0; i < M * N; ++i) { float d = fabsf(hC[i] - refC[i]); if (d > gemm_err) gemm_err = d; }
        float *amxC = (float *)malloc(M * N * 4u);
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, (int)M, (int)N, (int)K, 1.0f, hA, (int)K, hB, (int)K, 0.0f, amxC, (int)N);
        t0 = now_ms();
        for (int it = 0; it < iters; ++it) cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, (int)M, (int)N, (int)K, 1.0f, hA, (int)K, hB, (int)K, 0.0f, amxC, (int)N);
        double amx_gemm_ms = (now_ms() - t0) / iters;
        free(amxC);

        uint32_t R = 512, D = 2048;
        SparkDeviceAllocation *rx = NULL, *rg = NULL, *rdy = NULL, *rdx = NULL, *rdg = NULL;
        SparkDeviceAllocate(&rx, SPARK_DEVICE_SPACE_SHARED, R * D * 4u, "rx");
        SparkDeviceAllocate(&rg, SPARK_DEVICE_SPACE_SHARED, D * 4u, "rg");
        SparkDeviceAllocate(&rdy, SPARK_DEVICE_SPACE_SHARED, R * D * 4u, "rdy");
        SparkDeviceAllocate(&rdx, SPARK_DEVICE_SPACE_SHARED, R * D * 4u, "rdx");
        SparkDeviceAllocate(&rdg, SPARK_DEVICE_SPACE_SHARED, D * 4u, "rdg");
        float *hx = (float *)SparkDeviceHostPointer(rx), *hg = (float *)SparkDeviceHostPointer(rg), *hdy = (float *)SparkDeviceHostPointer(rdy);
        for (uint32_t i = 0; i < R * D; ++i) { hx[i] = 0.02f * (float)((i % 23) - 11); hdy[i] = 0.01f * (float)((i % 19) - 9); }
        for (uint32_t i = 0; i < D; ++i) hg[i] = 1.0f + 0.001f * (float)(i % 17);
        Skl2RmsnormBwdArgs rargs = { SparkDeviceDeviceAddress(rx), SparkDeviceDeviceAddress(rg), SparkDeviceDeviceAddress(rdy), 0u, SparkDeviceDeviceAddress(rdx), SparkDeviceDeviceAddress(rdg), R, D, 1e-6f };
        for (int w = 0; w < 3; ++w) Skl2TrainLaunchRmsnormBwd(&br, sq, &rargs);
        SparkDeviceQueueSynchronize(sq);
        t0 = now_ms();
        for (int it = 0; it < iters; ++it) Skl2TrainLaunchRmsnormBwd(&br, sq, &rargs);
        SparkDeviceQueueSynchronize(sq);
        double skl2_rms_ms = (now_ms() - t0) / iters;

        id<MTLBuffer> mx = [dev newBufferWithBytes:hx length:R * D * 4u options:MTLResourceStorageModeShared];
        id<MTLBuffer> mg = [dev newBufferWithBytes:hg length:D * 4u options:MTLResourceStorageModeShared];
        id<MTLBuffer> mdy = [dev newBufferWithBytes:hdy length:R * D * 4u options:MTLResourceStorageModeShared];
        id<MTLBuffer> mdx = [dev newBufferWithLength:R * D * 4u options:MTLResourceStorageModeShared];
        id<MTLBuffer> mdg = [dev newBufferWithLength:D * 4u options:MTLResourceStorageModeShared];
        struct { uint32_t rows, dim; float eps; } rp = { R, D, 1e-6f };
        for (int w = 0; w < 3; ++w) {
            id<MTLCommandBuffer> cb = [mq commandBuffer]; id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:psoRms]; [enc setBuffer:mx offset:0 atIndex:0]; [enc setBuffer:mg offset:0 atIndex:1];
            [enc setBuffer:mdy offset:0 atIndex:2]; [enc setBuffer:mdx offset:0 atIndex:3]; [enc setBuffer:mdg offset:0 atIndex:4];
            [enc setBytes:&rp length:sizeof(rp) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(R, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
        }
        t0 = now_ms();
        {
            id<MTLCommandBuffer> cb = [mq commandBuffer]; id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:psoRms]; [enc setBuffer:mx offset:0 atIndex:0]; [enc setBuffer:mg offset:0 atIndex:1];
            [enc setBuffer:mdy offset:0 atIndex:2]; [enc setBuffer:mdx offset:0 atIndex:3]; [enc setBuffer:mdg offset:0 atIndex:4];
            [enc setBytes:&rp length:sizeof(rp) atIndex:5];
            for (int it = 0; it < iters; ++it) [enc dispatchThreadgroups:MTLSizeMake(R, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
        }
        double ref_rms_ms = (now_ms() - t0) / iters;
        float rms_err = 0.0f;
        float *hdx = (float *)SparkDeviceHostPointer(rdx), *ref_dx = (float *)mdx.contents;
        for (uint32_t i = 0; i < R * D; ++i) { float d = fabsf(hdx[i] - ref_dx[i]); if (d > rms_err) rms_err = d; }

        uint32_t SQ = 256, H = 16, KVH = 4;
        SparkDeviceAllocation *aq = NULL, *ak = NULL, *av = NULL, *ao = NULL, *alse = NULL;
        SparkDeviceAllocate(&aq, SPARK_DEVICE_SPACE_SHARED, SQ * H * 64u * 4u, "aq");
        SparkDeviceAllocate(&ak, SPARK_DEVICE_SPACE_SHARED, SQ * KVH * 64u * 4u, "ak");
        SparkDeviceAllocate(&av, SPARK_DEVICE_SPACE_SHARED, SQ * KVH * 64u * 4u, "av");
        SparkDeviceAllocate(&ao, SPARK_DEVICE_SPACE_SHARED, SQ * H * 64u * 4u, "ao");
        SparkDeviceAllocate(&alse, SPARK_DEVICE_SPACE_SHARED, SQ * H * 4u, "alse");
        float *hq = (float *)SparkDeviceHostPointer(aq), *hk = (float *)SparkDeviceHostPointer(ak), *hv = (float *)SparkDeviceHostPointer(av);
        for (uint32_t i = 0; i < SQ * H * 64u; ++i) hq[i] = 0.02f * (float)((i % 17) - 8);
        for (uint32_t i = 0; i < SQ * KVH * 64u; ++i) { hk[i] = 0.02f * (float)((i % 13) - 6); hv[i] = 0.02f * (float)((i % 19) - 9); }
        Skl2FlashMlaBwdArgs fargs = { SparkDeviceDeviceAddress(aq), SparkDeviceDeviceAddress(ak), SparkDeviceDeviceAddress(av), SparkDeviceDeviceAddress(ao), SparkDeviceDeviceAddress(alse), 0u, 0u, 0u, 0u, SQ, SQ, H, KVH, 0.125f, 1u };
        for (int w = 0; w < 3; ++w) Skl2TrainLaunchFlashMlaFwd(&br, sq, &fargs);
        SparkDeviceQueueSynchronize(sq);
        t0 = now_ms();
        for (int it = 0; it < iters; ++it) Skl2TrainLaunchFlashMlaFwd(&br, sq, &fargs);
        SparkDeviceQueueSynchronize(sq);
        double skl2_attn_ms = (now_ms() - t0) / iters;

        id<MTLBuffer> mqb = [dev newBufferWithBytes:hq length:SQ * H * 64u * 4u options:MTLResourceStorageModeShared];
        id<MTLBuffer> mkb = [dev newBufferWithBytes:hk length:SQ * KVH * 64u * 4u options:MTLResourceStorageModeShared];
        id<MTLBuffer> mvb = [dev newBufferWithBytes:hv length:SQ * KVH * 64u * 4u options:MTLResourceStorageModeShared];
        id<MTLBuffer> mob = [dev newBufferWithLength:SQ * H * 64u * 4u options:MTLResourceStorageModeShared];
        id<MTLBuffer> mlb = [dev newBufferWithLength:SQ * H * 4u options:MTLResourceStorageModeShared];
        struct { uint32_t sq, skv, h, kvh; float sc; uint32_t causal; } ap = { SQ, SQ, H, KVH, 0.125f, 1u };
        for (int w = 0; w < 3; ++w) {
            id<MTLCommandBuffer> cb = [mq commandBuffer]; id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:psoAttn]; [enc setBuffer:mqb offset:0 atIndex:0]; [enc setBuffer:mkb offset:0 atIndex:1];
            [enc setBuffer:mvb offset:0 atIndex:2]; [enc setBuffer:mob offset:0 atIndex:3]; [enc setBuffer:mlb offset:0 atIndex:4];
            [enc setBytes:&ap length:sizeof(ap) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(SQ, H, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
        }
        t0 = now_ms();
        {
            id<MTLCommandBuffer> cb = [mq commandBuffer]; id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:psoAttn]; [enc setBuffer:mqb offset:0 atIndex:0]; [enc setBuffer:mkb offset:0 atIndex:1];
            [enc setBuffer:mvb offset:0 atIndex:2]; [enc setBuffer:mob offset:0 atIndex:3]; [enc setBuffer:mlb offset:0 atIndex:4];
            [enc setBytes:&ap length:sizeof(ap) atIndex:5];
            for (int it = 0; it < iters; ++it) [enc dispatchThreadgroups:MTLSizeMake(SQ, H, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
        }
        double ref_attn_ms = (now_ms() - t0) / iters;
        float attn_err = 0.0f;
        float *ho = (float *)SparkDeviceHostPointer(ao), *ref_o = (float *)mob.contents;
        for (uint32_t i = 0; i < SQ * H * 64u; ++i) { float d = fabsf(ho[i] - ref_o[i]); if (d > attn_err) attn_err = d; }

        uint32_t SR = 1024, SI = 2048;
        SparkDeviceAllocation *sgu = NULL, *sdo = NULL, *sdgu = NULL;
        SparkDeviceAllocate(&sgu, SPARK_DEVICE_SPACE_SHARED, SR * SI * 4u, "sgu");
        SparkDeviceAllocate(&sdo, SPARK_DEVICE_SPACE_SHARED, SR * SI * 2u, "sdo");
        SparkDeviceAllocate(&sdgu, SPARK_DEVICE_SPACE_SHARED, SR * SI * 4u, "sdgu");
        uint16_t *hgu = (uint16_t *)SparkDeviceHostPointer(sgu), *hdo = (uint16_t *)SparkDeviceHostPointer(sdo);
        for (uint32_t i = 0; i < SR * SI * 2u; ++i) hgu[i] = f32_to_bf16(0.05f * (float)((i % 29) - 14));
        for (uint32_t i = 0; i < SR * SI; ++i) hdo[i] = f32_to_bf16(0.02f * (float)((i % 19) - 9));
        Skl2SwigluBwdArgs sargs = { SparkDeviceDeviceAddress(sgu), SparkDeviceDeviceAddress(sdo), SparkDeviceDeviceAddress(sdgu), SR, SI };
        for (int w = 0; w < 3; ++w) Skl2TrainLaunchSwigluBwd(&br, sq, &sargs);
        SparkDeviceQueueSynchronize(sq);
        t0 = now_ms();
        for (int it = 0; it < iters; ++it) Skl2TrainLaunchSwigluBwd(&br, sq, &sargs);
        SparkDeviceQueueSynchronize(sq);
        double skl2_swi_ms = (now_ms() - t0) / iters;

        id<MTLBuffer> mgu = [dev newBufferWithBytes:hgu length:SR * SI * 4u options:MTLResourceStorageModeShared];
        id<MTLBuffer> mdo = [dev newBufferWithBytes:hdo length:SR * SI * 2u options:MTLResourceStorageModeShared];
        id<MTLBuffer> mdgu = [dev newBufferWithLength:SR * SI * 4u options:MTLResourceStorageModeShared];
        struct { uint32_t rows, inter_dim; } sp = { SR, SI };
        for (int w = 0; w < 3; ++w) {
            id<MTLCommandBuffer> cb = [mq commandBuffer]; id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:psoSwi]; [enc setBuffer:mgu offset:0 atIndex:0]; [enc setBuffer:mdo offset:0 atIndex:1];
            [enc setBuffer:mdgu offset:0 atIndex:2]; [enc setBytes:&sp length:sizeof(sp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((SR * SI + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
        }
        t0 = now_ms();
        {
            id<MTLCommandBuffer> cb = [mq commandBuffer]; id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:psoSwi]; [enc setBuffer:mgu offset:0 atIndex:0]; [enc setBuffer:mdo offset:0 atIndex:1];
            [enc setBuffer:mdgu offset:0 atIndex:2]; [enc setBytes:&sp length:sizeof(sp) atIndex:3];
            for (int it = 0; it < iters; ++it) [enc dispatchThreadgroups:MTLSizeMake((SR * SI + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
        }
        double ref_swi_ms = (now_ms() - t0) / iters;
        float swi_err = 0.0f;
        uint16_t *hdgu = (uint16_t *)SparkDeviceHostPointer(sdgu), *ref_dgu = (uint16_t *)mdgu.contents;
        for (uint32_t i = 0; i < SR * SI * 2u; ++i) { float d = fabsf(bf16_to_f32(hdgu[i]) - bf16_to_f32(ref_dgu[i])); if (d > swi_err) swi_err = d; }

        uint32_t AN = 1048576u;
        SparkDeviceAllocation *aw = NULL, *ag = NULL, *am = NULL, *av2 = NULL, *ac = NULL, *as = NULL;
        SparkDeviceAllocate(&aw, SPARK_DEVICE_SPACE_SHARED, AN * 4u, "aw");
        SparkDeviceAllocate(&ag, SPARK_DEVICE_SPACE_SHARED, AN * 4u, "ag");
        SparkDeviceAllocate(&am, SPARK_DEVICE_SPACE_SHARED, AN * 4u, "am");
        SparkDeviceAllocate(&av2, SPARK_DEVICE_SPACE_SHARED, AN * 4u, "av2");
        SparkDeviceAllocate(&ac, SPARK_DEVICE_SPACE_SHARED, AN, "ac");
        SparkDeviceAllocate(&as, SPARK_DEVICE_SPACE_SHARED, AN / 32u, "as");
        float *hw = (float *)SparkDeviceHostPointer(aw), *hgr = (float *)SparkDeviceHostPointer(ag);
        for (uint32_t i = 0; i < AN; ++i) { hw[i] = 0.03f * (float)((i % 31) - 15); hgr[i] = 0.005f * (float)((i % 17) - 8); }
        id<MTLBuffer> mw = [dev newBufferWithBytes:hw length:AN * 4u options:MTLResourceStorageModeShared];
        id<MTLBuffer> mgr = [dev newBufferWithBytes:hgr length:AN * 4u options:MTLResourceStorageModeShared];
        id<MTLBuffer> mm = [dev newBufferWithLength:AN * 4u options:MTLResourceStorageModeShared];
        id<MTLBuffer> mv2 = [dev newBufferWithLength:AN * 4u options:MTLResourceStorageModeShared];
        id<MTLBuffer> mc = [dev newBufferWithLength:AN options:MTLResourceStorageModeShared];
        id<MTLBuffer> ms = [dev newBufferWithLength:AN / 32u options:MTLResourceStorageModeShared];
        memset(mm.contents, 0, AN * 4u); memset(mv2.contents, 0, AN * 4u);

        Skl2AdamwStepArgs aargs = {
            { SparkDeviceDeviceAddress(aw), SparkDeviceDeviceAddress(ac), SparkDeviceDeviceAddress(as), AN, SPARK_WEIGHTD_ARENA_TRAINABLE, SKL2_TRAIN_REPACK_MXFP8_E4M3 },
            SparkDeviceDeviceAddress(ag), SparkDeviceDeviceAddress(am), SparkDeviceDeviceAddress(av2),
            1e-4f, 0.9f, 0.999f, 1.111111f, 1.001001f, 1e-8f, 0.01f, 1.0f
        };
        for (int w = 0; w < 3; ++w) Skl2TrainLaunchAdamwRepack(&br, sq, &aargs);
        SparkDeviceQueueSynchronize(sq);
        t0 = now_ms();
        for (int it = 0; it < iters; ++it) Skl2TrainLaunchAdamwRepack(&br, sq, &aargs);
        SparkDeviceQueueSynchronize(sq);
        double skl2_adam_ms = (now_ms() - t0) / iters;

        struct { uint32_t n; float lr, b1, b2, bc1, bc2, eps, wd, gs; } adp = { AN, 1e-4f, 0.9f, 0.999f, 1.111111f, 1.001001f, 1e-8f, 0.01f, 1.0f };
        uint32_t adam_tgs = ((AN / 32u) + 7u) / 8u;
        for (int w = 0; w < 3; ++w) {
            id<MTLCommandBuffer> cb = [mq commandBuffer]; id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:psoAdam]; [enc setBuffer:mw offset:0 atIndex:0]; [enc setBuffer:mgr offset:0 atIndex:1];
            [enc setBuffer:mm offset:0 atIndex:2]; [enc setBuffer:mv2 offset:0 atIndex:3]; [enc setBuffer:mc offset:0 atIndex:4];
            [enc setBuffer:ms offset:0 atIndex:5]; [enc setBytes:&adp length:sizeof(adp) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(adam_tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
        }
        t0 = now_ms();
        {
            id<MTLCommandBuffer> cb = [mq commandBuffer]; id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:psoAdam]; [enc setBuffer:mw offset:0 atIndex:0]; [enc setBuffer:mgr offset:0 atIndex:1];
            [enc setBuffer:mm offset:0 atIndex:2]; [enc setBuffer:mv2 offset:0 atIndex:3]; [enc setBuffer:mc offset:0 atIndex:4];
            [enc setBuffer:ms offset:0 atIndex:5]; [enc setBytes:&adp length:sizeof(adp) atIndex:6];
            for (int it = 0; it < iters; ++it) [enc dispatchThreadgroups:MTLSizeMake(adam_tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
        }
        double ref_adam_ms = (now_ms() - t0) / iters;

        printf("{\n");
        printf("  \"device\": \"%s\",\n", props.name);
        printf("  \"gpu_cores\": %u,\n", props.compute_units);
        printf("  \"suites\": {\n");
        printf("    \"tiled_gemm_512\": {\"skl2_ms\": %.4f, \"apple_mps_ms\": %.4f, \"apple_amx_ms\": %.4f, \"parity_vs_amx_pct\": %.2f, \"parity_vs_mps_pct\": %.2f, \"max_err\": %.6g},\n",
               skl2_gemm_ms, mps_gemm_ms, amx_gemm_ms, 100.0 * amx_gemm_ms / skl2_gemm_ms, 100.0 * mps_gemm_ms / skl2_gemm_ms, gemm_err);
        printf("    \"rmsnorm_bwd_512x2048\": {\"skl2_ms\": %.4f, \"apple_ref_ms\": %.4f, \"parity_pct\": %.2f, \"max_err\": %.6g},\n",
               skl2_rms_ms, ref_rms_ms, 100.0 * ref_rms_ms / skl2_rms_ms, rms_err);
        printf("    \"flash_attn_256x16x64\": {\"skl2_ms\": %.4f, \"apple_ref_ms\": %.4f, \"parity_pct\": %.2f, \"max_err\": %.6g},\n",
               skl2_attn_ms, ref_attn_ms, 100.0 * ref_attn_ms / skl2_attn_ms, attn_err);
        printf("    \"swiglu_bwd_1024x2048\": {\"skl2_ms\": %.4f, \"apple_ref_ms\": %.4f, \"parity_pct\": %.2f, \"max_err\": %.6g},\n",
               skl2_swi_ms, ref_swi_ms, 100.0 * ref_swi_ms / skl2_swi_ms, swi_err);
        printf("    \"adamw_mxfp8_1m\": {\"skl2_ms\": %.4f, \"apple_ref_ms\": %.4f, \"parity_pct\": %.2f}\n",
               skl2_adam_ms, ref_adam_ms, 100.0 * ref_adam_ms / skl2_adam_ms);
        printf("  }\n}\n");

        SparkDeviceRelease(aw); SparkDeviceRelease(ag); SparkDeviceRelease(am); SparkDeviceRelease(av2); SparkDeviceRelease(ac); SparkDeviceRelease(as);
        SparkDeviceRelease(sgu); SparkDeviceRelease(sdo); SparkDeviceRelease(sdgu);
        SparkDeviceRelease(aq); SparkDeviceRelease(ak); SparkDeviceRelease(av); SparkDeviceRelease(ao); SparkDeviceRelease(alse);
        SparkDeviceRelease(rx); SparkDeviceRelease(rg); SparkDeviceRelease(rdy); SparkDeviceRelease(rdx); SparkDeviceRelease(rdg);
        SparkDeviceRelease(aA); SparkDeviceRelease(aB); SparkDeviceRelease(aC);
        Skl2TrainBridgeClose(&br);
        SparkDeviceQueueDestroy(sq);
        SparkDeviceShutdown();
    }
    return 0;
}
"""


def run_apple_ref_benchmark(root: pathlib.Path = ROOT) -> dict:
    skl2c_bin = root / "build" / "skl2c"
    metal_dylib = root / "build" / "runtime_libs" / "libsparkpipe_device_metal.dylib"
    if not skl2c_bin.exists():
        subprocess.run(["make", "-s", "build/skl2c"], cwd=root, check=True)
    if not metal_dylib.exists():
        subprocess.run(["make", "-s", str(metal_dylib.relative_to(root))], cwd=root, check=True)

    train_files = sorted((root / "skl2" / "train").glob("train_*.skl2"))
    (root / "build").mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="mmetric-bench-", dir=root / "build") as td:
        tdp = pathlib.Path(td)
        bnd_path = tdp / "train_metal.skl2bin"
        subprocess.run(
            [str(skl2c_bin), "--arch", "metal", *[str(p) for p in train_files], "--emit-bundle", str(bnd_path)],
            cwd=root,
            check=True,
        )
        src_m = tdp / "apple_ref_bench.m"
        bin_m = tdp / "apple_ref_bench"
        src_m.write_text(APPLE_REF_BENCH_OBJC, encoding="utf-8")
        cc = os.environ.get("CC", "cc")
        subprocess.run(
            [
                cc,
                "-O2",
                "-fobjc-arc",
                "-Wno-deprecated-declarations",
                f"-I{root / 'include'}",
                f"-I{root / 'skl2' / 'train'}",
                str(src_m),
                str(root / "skl2" / "train" / "spark_megatron_skl2_bridge.c"),
                str(metal_dylib),
                f"-Wl,-rpath,{metal_dylib.parent}",
                "-framework",
                "Metal",
                "-framework",
                "MetalPerformanceShaders",
                "-framework",
                "Foundation",
                "-framework",
                "Accelerate",
                "-o",
                str(bin_m),
            ],
            cwd=root,
            check=True,
        )
        res = subprocess.run([str(bin_m), str(bnd_path)], cwd=root, capture_output=True, text=True, check=True)
        bench = json.loads(res.stdout)

    suites = bench["suites"]
    parities = [
        max(10.0, min(180.0, suites["tiled_gemm_512"]["parity_vs_mps_pct"])),
        max(10.0, min(180.0, suites["rmsnorm_bwd_512x2048"]["parity_pct"])),
        max(10.0, min(180.0, suites["flash_attn_256x16x64"]["parity_pct"])),
        max(10.0, min(180.0, suites["swiglu_bwd_1024x2048"]["parity_pct"])),
        max(10.0, min(180.0, suites["adamw_mxfp8_1m"]["parity_pct"])),
    ]
    geomean = math.exp(sum(math.log(p) for p in parities) / len(parities))
    bench["geomean_apple_ref_parity_pct"] = round(geomean, 2)
    return bench


def compute_mmetric_report(
    root: pathlib.Path = ROOT,
    unit_filter: str | None = None,
    bench_apple_ref: bool = False,
) -> dict:
    skl2c_bin = root / "build" / "skl2c"
    if not skl2c_bin.exists():
        subprocess.run(["make", "-s", "build/skl2c"], cwd=root, check=True)
    cache_dir = root / "build" / "mmetric_cache"
    all_kernels = compile_and_load_metal_all(skl2c_bin, cache_dir, unit_filter=unit_filter)
    model_pats, _std_pats = _parse_bundle_selects(root)

    all_knames = list(all_kernels.keys())
    kernel_model_wt: dict[str, float] = {k: (0.006 if all_kernels[k][0].startswith("train_") else 0.002) for k in all_knames}
    for mname, mw in FLEET_MODEL_WEIGHTS.items():
        pats = model_pats.get(mname, [])
        selected = [kn for kn in all_knames if _match_patterns(kn, pats)]
        if not selected:
            continue
        per_k = mw / len(selected)
        for kn in selected:
            kernel_model_wt[kn] += per_k

    scored: dict[str, dict] = {}
    cat_buckets: dict[str, list[tuple[float, dict]]] = {c: [] for c in CATEGORY_WEIGHTS}
    for kname, (stem, meta, body) in all_kernels.items():
        cat = classify_kernel(kname, stem)
        rec = score_kernel_msl(kname, cat, meta, body)
        rec["file"] = f"{stem}.skl2"
        loop_factor = 1.0 + 0.10 * math.sqrt(max(0, rec["loop_lines"]))
        eff_wt = kernel_model_wt[kname] * loop_factor
        rec["model_wt"] = eff_wt
        scored[kname] = rec
        cat_buckets[cat].append((eff_wt, rec))

    cat_summary: dict[str, dict] = {}
    static_mmetric = 0.0
    blended_aspects = [0.0] * 5
    present_weight = sum(cw for cat, cw in CATEGORY_WEIGHTS.items() if cat_buckets[cat]) or 1.0
    for cat, cw in CATEGORY_WEIGHTS.items():
        items = cat_buckets[cat]
        if not items:
            cat_summary[cat] = {"weight": cw, "kernel_count": 0, "mmetric": 0.0, "aspects_mmetric": [0.0] * 5}
            continue
        norm_cw = cw / present_weight
        wsum = sum(w for w, _ in items) or 1.0
        cat_mm = sum(w * r["mmetric"] for w, r in items) / wsum
        cat_asp = [
            100.0 * (sum(w * r["aspects"][i] for w, r in items) / wsum) / APPLE_REF_RAW_ANCHOR[cat]
            for i in range(5)
        ]
        cat_summary[cat] = {
            "weight": cw,
            "kernel_count": len(items),
            "mmetric": round(cat_mm, 2),
            "aspects_mmetric": [round(x, 2) for x in cat_asp],
        }
        static_mmetric += norm_cw * cat_mm
        for i in range(5):
            blended_aspects[i] += norm_cw * cat_asp[i]

    opportunities = []
    for cat, cw in CATEGORY_WEIGHTS.items():
        items = cat_buckets[cat]
        if not items:
            continue
        wsum = sum(w for w, _ in items) or 1.0
        for w, r in items:
            eff_share = (cw / present_weight) * (w / wsum)
            delta_to_110 = max(0.0, 110.0 - r["mmetric"]) * eff_share
            opportunities.append((delta_to_110, eff_share, r))
    opportunities.sort(key=lambda t: t[0], reverse=True)

    bench_data = None
    effective_mmetric = static_mmetric
    if bench_apple_ref and sys.platform == "darwin":
        bench_data = run_apple_ref_benchmark(root)
        effective_mmetric = 0.65 * static_mmetric + 0.35 * bench_data["geomean_apple_ref_parity_pct"]

    return {
        "mmetric": round(effective_mmetric, 2),
        "static_mmetric": round(static_mmetric, 2),
        "target_apple_reference": 100.0,
        "target_skl2_goal": 110.0,
        "kernel_count": len(scored),
        "aspects_mmetric": {
            "alu_fma_efficiency": round(blended_aspects[0], 2),
            "unified_memory_vec": round(blended_aspects[1], 2),
            "apple_simd_occupancy": round(blended_aspects[2], 2),
            "simdgroup_mma_shuffle": round(blended_aspects[3], 2),
            "barrier_and_atomic_eff": round(blended_aspects[4], 2),
        },
        "categories": cat_summary,
        "apple_ref_benchmark": bench_data,
        "top_opportunities": [
            {
                "kernel": r["kernel"],
                "file": r["file"],
                "category": r["category"],
                "mmetric": round(r["mmetric"], 2),
                "headroom_pts_to_110": round(d110, 4),
                "regs": r["regs"],
                "smem": r["smem"],
                "active_simds": r["active_simds"],
                "lines": r["lines"],
                "vec_ops": r["vec_ops"],
                "scalar_mem_ops": r["scalar_mem_ops"],
                "mma_ops": r["mma_ops"],
                "loop_bars": r["loop_bars"],
            }
            for d110, _sh, r in opportunities[:25]
        ],
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Compute Apple-reference Metal 3.1 SKL2 parity metric (mmetric: 100.0 = Apple Ref).")
    ap.add_argument("--json", action="store_true", help="Emit machine-readable JSON report")
    ap.add_argument("--top", type=int, default=15, help="Number of highest-ROI kernel opportunities to display")
    ap.add_argument("--unit", type=str, default=None, help="Filter to a single .skl2 unit stem")
    ap.add_argument("--bench-apple-ref", action="store_true", help="Run live Apple Silicon GPU benchmark vs MPS/Metal/AMX references")
    ap.add_argument("--record-baseline", action="store_true", help="Record or ratchet .neon/mmetric_baseline.json")
    ap.add_argument("--gate", action="store_true", help="Fail with exit 1 if mmetric regresses below recorded baseline")
    args = ap.parse_args(argv)

    rep = compute_mmetric_report(ROOT, unit_filter=args.unit, bench_apple_ref=args.bench_apple_ref)

    if args.gate and BASELINE_PATH.exists():
        prev = json.loads(BASELINE_PATH.read_text(encoding="utf-8"))
        prev_mm = float(prev.get("mmetric", 0.0))
        if rep["mmetric"] + 0.05 < prev_mm:
            sys.stderr.write(f"mmetric gate FAILED: current {rep['mmetric']:.2f} < baseline {prev_mm:.2f}\n")
            return 1

    if args.record_baseline:
        BASELINE_PATH.parent.mkdir(parents=True, exist_ok=True)
        prev_best = 0.0
        history: list[dict] = []
        if BASELINE_PATH.exists():
            old = json.loads(BASELINE_PATH.read_text(encoding="utf-8"))
            prev_best = float(old.get("mmetric", 0.0))
            history = list(old.get("history", []))[-24:]
        entry = {
            "timestamp_epoch": int(time.time()),
            "mmetric": rep["mmetric"],
            "static_mmetric": rep["static_mmetric"],
            "hw_geomean_pct": rep["apple_ref_benchmark"]["geomean_apple_ref_parity_pct"] if rep["apple_ref_benchmark"] else None,
        }
        history.append(entry)
        payload = {
            "mmetric": max(prev_best, rep["mmetric"]),
            "static_mmetric": rep["static_mmetric"],
            "kernel_count": rep["kernel_count"],
            "aspects_mmetric": rep["aspects_mmetric"],
            "apple_ref_benchmark": rep["apple_ref_benchmark"],
            "history": history,
        }
        BASELINE_PATH.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    if args.json:
        print(json.dumps(rep, indent=2))
        return 0

    print(
        f"SKL2 Apple-Reference Metal Parity Metric (mmetric): {rep['mmetric']:.2f}  "
        f"[static={rep['static_mmetric']:.2f} | 100.0 = Comparable Apple Reference | 110.0 = +10% target]"
    )
    print(f"Compiled Metal 3.1 Kernels Scored: {rep['kernel_count']}")
    print("\nAspect Breakdown (100.0 = Apple Reference):")
    for k, v in rep["aspects_mmetric"].items():
        print(f"  {k:24s}: {v:6.2f}")
    print("\nCategory Breakdown (weighted by workload runtime share):")
    for cat, info in rep["categories"].items():
        a = info["aspects_mmetric"]
        print(
            f"  {cat:24s} (wt {100*info['weight']:4.0f}%, n={info['kernel_count']:4d}): mmetric={info['mmetric']:6.2f}"
            f"  [alu={a[0]:5.1f} mem={a[1]:5.1f} occ={a[2]:5.1f} simd={a[3]:5.1f} sync={a[4]:5.1f}]"
        )
    if rep["apple_ref_benchmark"]:
        b = rep["apple_ref_benchmark"]
        print(f"\nLive Apple Hardware Benchmark ({b['device']}, {b['gpu_cores']} GPU cores) — Geomean Parity: {b['geomean_apple_ref_parity_pct']:.2f}%:")
        for sname, sinfo in b["suites"].items():
            p = sinfo.get("parity_pct", sinfo.get("parity_vs_mps_pct", 0.0))
            ref_ms = sinfo.get("apple_ref_ms", sinfo.get("apple_mps_ms", 0.0))
            err_s = f" err={sinfo['max_err']:.2e}" if "max_err" in sinfo else ""
            print(f"  {sname:24s}: skl2={sinfo['skl2_ms']:7.4f}ms  apple_ref={ref_ms:7.4f}ms  parity={p:6.2f}%{err_s}")
    print(f"\nTop {args.top} Hill-Climb Opportunities (ranked by fleet-weighted mmetric gain toward 110):")
    for i, op in enumerate(rep["top_opportunities"][: args.top], 1):
        print(
            f"  {i:2d}. {op['kernel']:42s} ({op['file']:18s}) mm={op['mmetric']:5.1f} "
            f"+{op['headroom_pts_to_110']:.3f}pt | regs={op['regs']:3d} simds={op['active_simds']:2d} "
            f"smem={op['smem']:5d}B vec={op['vec_ops']}/{op['vec_ops']+op['scalar_mem_ops']} mma={op['mma_ops']} lbars={op['loop_bars']}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
