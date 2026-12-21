#!/usr/bin/env python3
"""Inference-weighted SM121 SASS CUDA-parity metric (cmetric: 100.0 = CUDA, 110.0 = +10%).

Decodes every compiled SM121 kernel's .text SASS instructions and .nv.info resource
usage, weights kernels by RAIS v1.1 19-model fleet weights and inference runtime
category shares, and evaluates 5 orthogonal microarchitectural dimensions anchored
to Wave-9 CUDA 13.0 sm_121a (52.15 Fleet RAIS = 100.0 cmetric).
"""
from __future__ import annotations

import argparse
import concurrent.futures
import glob
import hashlib
import json
import math
import os
import pathlib
import struct
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parent.parent

# Exact RAIS v1.1 19-model fleet weights mapped to skl2/models/families.skl2 model IDs.
FLEET_MODEL_WEIGHTS: dict[str, float] = {
    "kimi_k31_pro": 0.220,       # kimi-k3.1-pro (13.0%) + kimi-k3 (9.0%) share k3_*
    "glm53": 0.150,              # glm-5.3 (12.0%) + a.x-k2 (3.0%) MLA/FP8 family
    "glm53_flash": 0.110,        # glm-5.3-flash (11.0%)
    "deepseek_v41_flash": 0.100, # deepseek-v4.1-flash (10.0%)
    "qwen38_27b": 0.050,         # qwen3.8-27b / fp8 (5.0%)
    "qwen38_max": 0.040,         # qwen3.8-max (4.0%)
    "mimo26": 0.070,             # mimo-v2.6-pro (3.5%) + mimo-v2.6-flash (3.5%)
    "hy4": 0.035,                # hy4-preview (3.5%)
    "gemma4_31b": 0.030,         # gemma-4-31b (3.0%)
    "gemma4_26b_a4b": 0.030,     # gemma-4-26b-a4b (3.0%)
    "ling_30_flash": 0.030,      # ling-3.0-flash (3.0%)
    "muse_spark": 0.025,         # muse-glimmer-30b / muse_spark (2.5%)
    "qwen38_flash": 0.025,       # qwen3.8-flash (2.5%)
    "motif": 0.030,              # k-exaone-2.0 / motif MLA+HC class (3.0%)
    "beam": 0.030,               # solar-open-2 / beam MoE BF16 class (3.0%)
    "raon1": 0.025,              # laguna-s-2.1 / raon1 hybrid MoE class (2.5%)
}

# Inference GPU-kernel wall-clock share across the RAIS v1.1 workload mix
# (P1 B1 short/long, P2b B1/B8 spec verify, P3 B4..64 + B8 long, P4 8K/32K prefill + warm TTFT).
CATEGORY_WEIGHTS: dict[str, float] = {
    "mma_gemm_moe": 0.30,
    "attention_indexer": 0.26,
    "skinny_gemv": 0.22,
    "recurrent_hybrid": 0.10,
    "norm_hc_route_epilogue": 0.12,
}

# Aspect weights within each category (each row sums to 1.00):
#   (cycle_eff, mem_overlap, occupancy, tc_udp, sync_pdl)
CATEGORY_ASPECT_WEIGHTS: dict[str, tuple[float, float, float, float, float]] = {
    "mma_gemm_moe":           (0.34, 0.26, 0.14, 0.20, 0.06),
    "attention_indexer":      (0.28, 0.30, 0.22, 0.12, 0.08),
    "skinny_gemv":            (0.28, 0.32, 0.24, 0.08, 0.08),
    "recurrent_hybrid":       (0.32, 0.24, 0.24, 0.10, 0.10),
    "norm_hc_route_epilogue": (0.34, 0.18, 0.22, 0.14, 0.12),
}

# Raw physical efficiency anchor corresponding to 100.0 = Wave-9 CUDA (nvcc sm_121a, 52.15 RAIS),
# calibrated against the 19-model GB10 hardware receipts (Wave-9/7H CUDA vs W5U-skl2) with
# TP16 fixed C2C/RDMA wire floor factored out:
#   mma_gemm_moe (~84.2), attention_indexer (~79.8), skinny_gemv (~89.5),
#   recurrent_hybrid (~84.0), norm_hc_route_epilogue (~87.0) => ~84.3 blended on origin/main.
CUDA_RAW_ANCHOR: dict[str, float] = {
    "mma_gemm_moe": 0.785,
    "attention_indexer": 0.742,
    "skinny_gemv": 0.865,
    "recurrent_hybrid": 0.752,
    "norm_hc_route_epilogue": 0.770,
}

# SM121 12-bit / 16-bit opcode classification (from skl2/compiler_c/sklc_isa_sm121.c).
OPC12_KIND: dict[int, str] = {
    0x202: "MOV_R",
    0x802: "MOV_I",
    0xC02: "MOV_U",
    0x210: "IADD3_R",
    0x810: "IADD3_I",
    0x220: "FMUL_R",
    0x820: "FMUL_I",
    0x221: "FADD_R",
    0x421: "FADD_I",
    0x223: "FFMA_R",
    0x823: "FFMA_I",
    0x547: "BRA",
    0x947: "BRA",
    0x94D: "EXIT",
    0x97E: "LDG256",
    0x97F: "STG256",
    0x981: "LDG",
    0x986: "STG",
    0x388: "STS",
    0x988: "STS",
    0x290: "UIADD3_R",
    0x890: "UIADD3_I",
    0x2CA: "R2UR",
    0x5B4: "UTMALDG",
    0x9A3: "ATOMG_FP",
    0x9A6: "REDG_FP",
    0x9A7: "SYNCS_ARRIVE",
    0x9A8: "ATOMG",
    0x3A9: "ATOMG_CAS",
    0xFAE: "LDGSTS",
}

OPC16_KIND: dict[int, str] = {
    0x7918: "NOP",
    0x7B1D: "BAR_SYNC",
    0x7948: "WARPSYNC",
    0x7945: "BSSY",
    0x7941: "BSYNC",
    0x782E: "ACQBULK",
    0x782D: "PREEXIT",
    0x7919: "S2R",
    0x79C3: "S2UR",
    0x7B82: "LDC",
    0x77AC: "LDCU",
    0x7805: "CS2R",
    0x7806: "VOTE",
    0x7309: "POPC",
    0x7301: "BREV",
    0x7300: "FLO",
    0x795D: "NANOSLEEP",
    0x7882: "UMOV_I",
    0x7C82: "UMOV_R",
    0x7291: "ULEA",
    0x72A4: "UIMAD_R",
    0x78A4: "UIMAD_I",
    0x7899: "USHF_I",
    0x7292: "ULOP3_R",
    0x7892: "ULOP3_I",
    0x728C: "UISETP_R",
    0x788C: "UISETP_I",
    0x75B2: "SYNCS_EXCH",
    0x75A7: "SYNCS_TRYWAIT",
    0x7235: "IADD64",
    0x7824: "IMAD_I",
    0x7224: "IMAD_R",
    0x7825: "IMAD_WIDE_I",
    0x7225: "IMAD_WIDE_R",
    0x7819: "SHF_I",
    0x7219: "SHF_R",
    0x7812: "LOP3_I",
    0x7212: "LOP3_R",
    0x7816: "PRMT_I",
    0x720C: "ISETP_R",
    0x780C: "ISETP_I",
    0x720B: "FSETP_R",
    0x780B: "FSETP_I",
    0x7807: "SEL_I",
    0x7207: "SEL_R",
    0x7245: "I2FP",
    0x7209: "FMNMX",
    0x7308: "MUFU",
    0x723E: "F2FP",
    0x7230: "HADD2",
    0x7832: "HMUL2_I",
    0x7232: "HMUL2_R",
    0x7F89: "SHFL",
    0x7589: "SHFL_IDX",
    0x7984: "LDS",
    0x783B: "LDSM",
    0x723C: "HMMA",
    0x747A: "QMMA",
    0x747F: "OMMA",
    0x79AF: "LDGDEPBAR",
    0x791A: "DEPBAR_LE",
    0x7992: "MEMBAR",
    0x79AB: "ERRBAR",
    0x75AB: "CGAERRBAR",
    0x79C7: "UCGABAR_ARV",
    0x7DC7: "UCGABAR_WAIT",
    0x7980: "LD_GEN",
    0x798F: "CCTL",
}


def decode_insn(lo: int, hi: int) -> tuple[str, int, int, int, int, int]:
    opc16 = lo & 0xFFFF
    kind = OPC16_KIND.get(opc16)
    if kind is None:
        kind = OPC12_KIND.get(lo & 0xFFF, "OTHER")
    stall = (hi >> 41) & 0xF
    wr = (hi >> 46) & 0x7
    rd = (hi >> 49) & 0x7
    wait = (hi >> 52) & 0x3F
    reuse = (hi >> 58) & 0xF
    return kind, stall, wr, rd, wait, reuse


def parse_cubin_text_sections(blob: bytes) -> dict[str, list[tuple[int, int]]]:
    if len(blob) < 64 or blob[:4] != b"\x7fELF":
        return {}
    shoff = struct.unpack_from("<Q", blob, 40)[0]
    shentsize, shnum, shstrndx = struct.unpack_from("<HHH", blob, 58)
    if shnum == 0 or shoff + shnum * shentsize > len(blob):
        return {}
    shdrs = [
        struct.unpack_from("<IIQQQQIIQQ", blob, shoff + i * shentsize)
        for i in range(shnum)
    ]
    str_sh = shdrs[shstrndx]
    strtab = blob[str_sh[4] : str_sh[4] + str_sh[5]]

    def sec_name(noff: int) -> str:
        end = strtab.find(b"\x00", noff)
        return strtab[noff : (end if end >= 0 else len(strtab))].decode("utf-8", "replace")

    out: dict[str, list[tuple[int, int]]] = {}
    for sh in shdrs:
        nm = sec_name(sh[0])
        if not nm.startswith(".text."):
            continue
        kname = nm[6:]
        off, sz = sh[4], sh[5]
        raw_insns = [
            struct.unpack_from("<QQ", blob, off + p)
            for p in range(0, sz, 16)
            if off + p + 16 <= len(blob)
        ]
        # Strip trailing alignment NOPs and self-BRA padding added by sklc_build_cubin.
        while raw_insns and (raw_insns[-1][0] & 0xFFFF) == 0x7918 and ((raw_insns[-1][1] >> 41) & 0xF) == 0:
            raw_insns.pop()
        if raw_insns and (raw_insns[-1][0] & 0xFFF) == 0x947 and ((raw_insns[-1][1] >> 41) & 0xF) == 0:
            raw_insns.pop()
        out[kname] = raw_insns
    return out


def parse_manifest(text: str) -> dict[str, dict]:
    kernels: dict[str, dict] = {}
    for line in text.splitlines():
        parts = line.split()
        if len(parts) >= 13 and parts[0] == "kernel":
            kname = parts[1]
            kernels[kname] = {
                "registers": int(parts[5]),
                "barriers": int(parts[7]),
                "stack": int(parts[9]),
                "smem": int(parts[15]),
                "threads": 128,
            }
        elif len(parts) >= 6 and parts[0] == "bound" and parts[2] == "maxntid":
            if parts[1] in kernels:
                kernels[parts[1]]["threads"] = int(parts[3])
    return kernels


def classify_kernel(kname: str, src_stem: str) -> str:
    kl = kname.lower()
    if src_stem in ("mma_gemm", "mxfp_gemm"):
        return "mma_gemm_moe"
    if src_stem == "moe_mma":
        if any(t in kl for t in ("_m1_", "_r1", "_r2", "_r4", "skinny")):
            return "skinny_gemv"
        return "mma_gemm_moe"
    if src_stem in ("attention", "indexer"):
        return "attention_indexer"
    if src_stem in ("linear", "head"):
        if "mma" in kl or "gemm" in kl:
            return "mma_gemm_moe"
        return "skinny_gemv"
    if src_stem in ("recurrent", "nemotron_h"):
        if "mma" in kl or "moe" in kl:
            return "mma_gemm_moe"
        if "attn" in kl or "gqa" in kl:
            return "attention_indexer"
        if "rmsnorm" in kl or "route" in kl:
            return "norm_hc_route_epilogue"
        return "recurrent_hybrid"
    if src_stem in ("norm_rope", "hyperconn", "moe_route", "route_quant", "collective", "stage_mem"):
        if "mma" in kl:
            return "mma_gemm_moe"
        if "skinny" in kl:
            return "skinny_gemv"
        return "norm_hc_route_epilogue"
    # Model-family specific .skl2 files (ernie55, gigachat4, inkling2, minimax_m3, mistral4, muse_spark, raon1, step5, beam, ergo, nemotron_sigma)
    if any(t in kl for t in ("_mma_", "_gemm_", "experts_m4", "experts_m8", "experts_m16", "_qmma_", "_omma_")):
        return "mma_gemm_moe"
    if any(t in kl for t in ("attn", "attend", "gqa", "mla", "dsa", "vha", "index", "kv_b_")):
        return "attention_indexer"
    if any(t in kl for t in ("gdn", "kda", "mamba", "ssm", "conv", "delta_rule")):
        return "recurrent_hybrid"
    if any(t in kl for t in ("skinny", "experts_m1", "_gemv", "head_")):
        return "skinny_gemv"
    return "norm_hc_route_epilogue"


def sm121_active_warps(threads: int, regs: int, smem_bytes: int) -> tuple[int, int]:
    warps_per_cta = max(1, (threads + 31) // 32)
    max_ctas = min(24, 48 // warps_per_cta)
    if regs > 0:
        regs_per_warp = ((regs * 32) + 255) & ~255
        max_ctas = min(max_ctas, (65536 // regs_per_warp) // warps_per_cta)
    if smem_bytes > 0:
        smem_alloc = (smem_bytes + 127) & ~127
        smem_ctas = 101376 // smem_alloc if smem_alloc <= 101376 else 0
        max_ctas = min(max_ctas, smem_ctas)
    max_ctas = max(0, max_ctas)
    return max_ctas, max_ctas * warps_per_cta


def decode_bra_target(idx: int, lo: int, hi: int) -> int:
    off4 = ((lo >> 16) & 0xFF) | (((lo >> 34) & 0x3FFFFFFF) << 8) | ((hi & 0x3FFFF) << 38)
    if off4 & (1 << 55):
        off4 -= 1 << 56
    delta_insns = (off4 * 4) // 16
    return idx + 1 + delta_insns


def score_kernel_sass(
    kname: str,
    cat: str,
    meta: dict,
    raw_insns: list[tuple[int, int]],
    arch: str = "sm121",
) -> dict:
    n = len(raw_insns)
    if n == 0:
        return {"raw_eff": 0.5, "cmetric": 65.0, "aspects": (0.5,) * 5, "insns": 0}

    decoded = [decode_insn(lo, hi) for lo, hi in raw_insns]
    in_loop = [0] * n
    loop_count = 0
    for idx, (lo, hi) in enumerate(raw_insns):
        if (lo & 0xFFF) in (0x947, 0x547):
            tgt = decode_bra_target(idx, lo, hi)
            if 0 <= tgt <= idx:
                loop_count += 1
                for k in range(tgt, idx + 1):
                    in_loop[k] = max(in_loop[k], 1)

    # 1. Weighted cycle & instruction accounting (loop body weighted 4x vs 1x outside).
    productive_kinds = {
        "HMMA", "QMMA", "OMMA",
        "FFMA_R", "FFMA_I", "FADD_R", "FADD_I", "FMUL_R", "FMUL_I",
        "FMNMX", "MUFU", "F2FP", "HADD2", "HMUL2_I", "HMUL2_R", "I2FP",
        "LDG", "LDG256", "STG", "STG256", "LDS", "STS", "LDSM", "LDGSTS", "UTMALDG",
        "ATOMG", "ATOMG_CAS", "ATOMG_FP", "REDG_FP", "SHFL", "SHFL_IDX", "VOTE", "POPC", "BREV", "FLO", "PRMT_I",
    }
    addr_int_kinds = {
        "IADD3_R", "IADD3_I", "IADD64", "IMAD_I", "IMAD_R", "IMAD_WIDE_I", "IMAD_WIDE_R",
        "SHF_I", "SHF_R", "LOP3_I", "LOP3_R", "ISETP_R", "ISETP_I", "FSETP_R", "FSETP_I",
        "SEL_I", "SEL_R",
    }
    udp_kinds = {
        "LDCU", "S2UR", "UMOV_I", "UMOV_R", "R2UR", "ULEA",
        "UIADD3_R", "UIADD3_I", "UIMAD_R", "UIMAD_I", "USHF_I",
        "ULOP3_R", "ULOP3_I", "UISETP_R", "UISETP_I", "UTMALDG",
    }
    distinct_mov_u_urs: set[int] = set()

    w_prod_cyc = 0.0
    w_tot_cyc = 0.0
    w_mov_r = 0.0
    w_nop = 0.0
    w_insns = 0.0
    mma_insns = 0.0
    loop_insns = 0
    loop_bar_sync = 0
    loop_bssy = 0
    udp_ops = 0
    scalar_ldc_s2r = 0
    reuse_flags = 0

    # Memory latency hiding tracking: track issue cycle per scoreboard SB0..SB5.
    cur_cyc = 0
    sb_issue_cyc = [-1] * 6
    sb_is_mem = [False] * 6
    mem_wait_dists: list[int] = []
    mem_loads = 0
    wide_mem_loads = 0
    ldgsts_count = 0
    depbar_nonzero = 0
    distinct_wr_sbs: set[int] = set()
    has_acqbulk = False
    has_preexit = False
    work_before_acqbulk = 0

    for idx, ((lo, hi), (kind, stall, wr, _rd, wait, reuse)) in enumerate(zip(raw_insns, decoded)):
        wt = 4.0 if in_loop[idx] else 1.0
        st = max(1, stall)
        w_insns += wt
        if reuse:
            reuse_flags += bin(reuse).count("1")
        if in_loop[idx]:
            loop_insns += 1
            if kind == "BAR_SYNC":
                loop_bar_sync += 1
            elif kind == "BSSY":
                loop_bssy += 1

        if kind == "ACQBULK":
            has_acqbulk = True
        elif kind == "PREEXIT":
            has_preexit = True
        elif not has_acqbulk and kind in ("LDG", "LDG256", "LDGSTS", "LDC", "LDCU", "S2R", "S2UR"):
            work_before_acqbulk += 1

        if kind in udp_kinds:
            udp_ops += 1
        elif kind in ("LDC", "S2R"):
            scalar_ldc_s2r += (3 if in_loop[idx] else 1)

        # Check scoreboard waits before advancing cur_cyc.
        if wait:
            for sb in range(6):
                if (wait & (1 << sb)) and sb_issue_cyc[sb] >= 0:
                    if sb_is_mem[sb]:
                        mem_wait_dists.append(max(0, cur_cyc - sb_issue_cyc[sb]))
                    sb_issue_cyc[sb] = -1
                    sb_is_mem[sb] = False

        if kind == "LDG" and ((lo >> 16) & 0xFF) == 0xFF:
            mem_wait_dists.append(72)
        elif kind in ("LDG", "LDG256", "LDS", "LDSM", "LDGSTS"):
            mem_loads += int(wt)
            if kind in ("LDG256", "LDGSTS", "LDSM"):
                wide_mem_loads += int(wt)
            elif kind == "LDG" and ((hi & 0x1F00) in (0x1D00, 0x1B00)):
                wide_mem_loads += int(wt)
            elif kind == "LDS" and ((hi & 0x0F00) in (0x0C00, 0x0A00)):
                wide_mem_loads += int(wt)
            if kind == "LDGSTS":
                ldgsts_count += int(wt)
            if wr < 6:
                distinct_wr_sbs.add(wr)
                if sb_issue_cyc[wr] < 0:
                    sb_issue_cyc[wr] = cur_cyc
                    sb_is_mem[wr] = True
        elif kind == "LDGDEPBAR":
            distinct_wr_sbs.add(0)
            if sb_issue_cyc[0] < 0:
                sb_issue_cyc[0] = cur_cyc
                sb_is_mem[0] = True
        elif kind == "DEPBAR_LE":
            cnt = (lo >> 38) & 0x3F
            if cnt > 0:
                depbar_nonzero += 1
                mem_wait_dists.append(96)
            elif sb_issue_cyc[0] >= 0:
                mem_wait_dists.append(max(0, cur_cyc - sb_issue_cyc[0]))
                sb_issue_cyc[0] = -1

        # Productive cycle credit vs total scheduled stall cost.
        if kind in ("HMMA", "QMMA", "OMMA"):
            mma_insns += wt
            prod = min(st, 16 if kind in ("QMMA", "OMMA") else 10)
            w_prod_cyc += wt * prod
        elif kind in productive_kinds:
            w_prod_cyc += wt * min(st, 4.5)
        elif kind in addr_int_kinds:
            w_prod_cyc += wt * min(st, 2.2)
        elif kind in udp_kinds:
            w_prod_cyc += wt * min(st, 2.5)
        elif kind == "MOV_U":
            ur_src = (lo >> 32) & 0xFF
            if ur_src not in distinct_mov_u_urs:
                distinct_mov_u_urs.add(ur_src)
                w_prod_cyc += wt * 0.45
            else:
                w_mov_r += 0.5 * wt
        elif kind == "MOV_I":
            w_prod_cyc += wt * 1.2
        elif kind == "MOV_R":
            w_mov_r += wt
            w_prod_cyc += wt * 0.25
        elif kind == "NOP":
            w_nop += wt

        w_tot_cyc += wt * st
        cur_cyc += st

    # Aspect A: Hot-path execution cycle efficiency (0..1).
    base_cyc_eff = w_prod_cyc / max(1.0, w_tot_cyc)
    mov_ratio = w_mov_r / max(1.0, w_insns)
    nop_ratio = w_nop / max(1.0, w_insns)
    reuse_bonus = min(0.04, 0.08 * (reuse_flags / max(1, n)))
    aspect_cycle = max(0.20, min(0.98, base_cyc_eff * 1.12 - 0.55 * mov_ratio - 0.35 * nop_ratio + reuse_bonus))

    # Aspect B: Memory latency hiding & scoreboard overlap (0..1).
    if mem_loads == 0:
        aspect_mem = 0.80
    else:
        avg_dist = (sum(mem_wait_dists) / len(mem_wait_dists)) if mem_wait_dists else 24.0
        # SM121 LPDDR5X L2 ~120 cyc vs SM120 GDDR7 higher-clock L2/DRAM ~144 cyc.
        target_dist = 144.0 if arch == "sm120" else 120.0
        dist_score = min(1.0, math.log1p(max(0.0, avg_dist)) / math.log1p(target_dist))
        sb_score = min(1.0, (len(distinct_wr_sbs) + (2 if depbar_nonzero > 0 else 0)) / 4.0)
        vec_score = wide_mem_loads / max(1, mem_loads)
        if ldgsts_count > 0 and depbar_nonzero == 0:
            # Synchronous ldgsts + depbar_le(0) leaves async overlap on the table!
            sb_score *= 0.65
        aspect_mem = max(0.20, min(0.98, 0.45 * dist_score + 0.30 * sb_score + 0.25 * vec_score))

    # Aspect C: GB10 SM121 warp occupancy & zero-spill residency (0..1).
    regs = meta["registers"]
    threads = meta["threads"]
    smem = meta["smem"]
    stack = meta["stack"]
    _ctas, active_warps = sm121_active_warps(threads, regs, smem)
    target_warps = {
        "mma_gemm_moe": 12.0,
        "attention_indexer": 20.0,
        "skinny_gemv": 24.0,
        "recurrent_hybrid": 16.0,
        "norm_hc_route_epilogue": 24.0,
    }[cat]
    occ_ratio = min(1.15, active_warps / target_warps)
    # Smooth credit within 8-register allocation quantum so reducing reg pressure toward next cliff helps slightly,
    # with the major jump when crossing an actual GB10 occupancy cliff.
    reg_headroom = max(0.0, (128.0 - min(128.0, float(regs))) / 128.0) * 0.06
    spill_pen = 0.35 if stack > 0 else 0.0
    aspect_occ = max(0.15, min(0.98, 0.80 * occ_ratio + reg_headroom - spill_pen))

    # Aspect D: Tensor-Core & Uniform Datapath (UDP) utilization (0..1).
    udp_eff_ops = udp_ops + len(distinct_mov_u_urs)
    udp_ratio = udp_eff_ops / max(1.0, udp_eff_ops + scalar_ldc_s2r)
    if cat == "mma_gemm_moe":
        tc_density = (mma_insns * 12.0) / max(1.0, w_tot_cyc)
        if mma_insns > 0:
            aspect_tc_udp = max(0.25, min(0.98, 0.75 * min(1.05, tc_density / 0.52) + 0.25 * min(1.0, udp_ratio * 2.2)))
        else:
            aspect_tc_udp = max(0.25, min(0.85, 0.55 * aspect_cycle + 0.45 * min(1.0, udp_ratio * 2.2)))
    elif cat == "attention_indexer" and mma_insns > 0:
        tc_density = (mma_insns * 12.0) / max(1.0, w_tot_cyc)
        aspect_tc_udp = max(0.30, min(0.98, 0.65 * min(1.05, tc_density / 0.35) + 0.35 * min(1.0, udp_ratio * 2.2)))
    else:
        # Scalar/vector kernels: UDP offloading of warp-uniform params/SRs saves R regs and LDC stalls.
        aspect_tc_udp = max(0.30, min(0.96, 0.45 + 0.50 * min(1.0, udp_ratio * 2.5)))

    # Aspect E: Synchronization, divergence & PDL overlap (0..1).
    pdl_score = (0.45 if has_acqbulk else 0.0) + (0.35 if has_preexit else 0.0) + (0.20 if work_before_acqbulk >= 2 else 0.05)
    bar_pen = min(0.35, 0.09 * loop_bar_sync) if loop_insns > 0 else 0.0
    div_pen = min(0.20, 0.05 * loop_bssy) if loop_insns > 0 else 0.0
    aspect_sync = max(0.20, min(0.98, 0.65 * pdl_score + 0.35 - bar_pen - div_pen))

    aw = CATEGORY_ASPECT_WEIGHTS[cat]
    aspects = (aspect_cycle, aspect_mem, aspect_occ, aspect_tc_udp, aspect_sync)
    raw_eff = sum(w * a for w, a in zip(aw, aspects))
    cmetric = 100.0 * (raw_eff / CUDA_RAW_ANCHOR[cat])
    return {
        "kernel": kname,
        "category": cat,
        "raw_eff": raw_eff,
        "cmetric": cmetric,
        "aspects": aspects,
        "insns": n,
        "loop_insns": loop_insns,
        "regs": regs,
        "smem": smem,
        "threads": threads,
        "active_warps": active_warps,
        "mov_r_wt": round(w_mov_r, 1),
        "nop_wt": round(w_nop, 1),
        "mma_wt": round(mma_insns, 1),
        "avg_mem_dist": round(sum(mem_wait_dists) / len(mem_wait_dists), 1) if mem_wait_dists else 0.0,
        "sbs": len(distinct_wr_sbs),
        "udp_ops": udp_eff_ops,
        "ldc_s2r": scalar_ldc_s2r,
        "loop_bars": loop_bar_sync,
    }


def _file_digest(paths: list[pathlib.Path]) -> str:
    h = hashlib.sha256()
    for p in paths:
        h.update(str(p.name).encode("utf-8"))
        h.update(b"\x00")
        h.update(p.read_bytes())
        h.update(b"\x00")
    return h.hexdigest()


def compile_and_load_all(skl2c_bin: pathlib.Path, cache_dir: pathlib.Path, arch: str = "sm121") -> tuple[dict[str, tuple[str, dict, list]], dict]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    bin_sha = hashlib.sha256(skl2c_bin.read_bytes()).hexdigest()[:16]
    stdlib_files = sorted((ROOT / "skl2" / "stdlib").glob("*.skl2"))
    std_sha = _file_digest(stdlib_files)[:16]
    kernel_files = sorted((ROOT / "skl2" / "kernels").glob("*.skl2"))
    arch_pfx = "" if arch == "sm121" else f"{arch}_"

    def build_one(kfile: pathlib.Path) -> tuple[str, str, bytes]:
        f_sha = hashlib.sha256(kfile.read_bytes()).hexdigest()[:16]
        key = f"{arch_pfx}{kfile.stem}_{bin_sha}_{std_sha}_{f_sha}"
        cb_path = cache_dir / f"{key}.cubin"
        mf_path = cache_dir / f"{key}.manifest"
        if not (cb_path.exists() and mf_path.exists()):
            with tempfile.TemporaryDirectory() as td:
                t_cb = pathlib.Path(td) / "out.cubin"
                t_mf = pathlib.Path(td) / "out.manifest"
                subprocess.run(
                    [str(skl2c_bin), "--arch", arch, str(kfile), "-o", str(t_cb), "--manifest", str(t_mf)],
                    cwd=ROOT,
                    check=True,
                )
                cb_path.write_bytes(t_cb.read_bytes())
                mf_path.write_text(t_mf.read_text(encoding="utf-8"), encoding="utf-8")
        return kfile.stem, mf_path.read_text(encoding="utf-8"), cb_path.read_bytes()

    workers = min(len(kernel_files), os.cpu_count() or 4)
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        built = list(pool.map(build_one, kernel_files))

    mplan_res = subprocess.run(
        [str(skl2c_bin), "--model", "all"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    model_plan = json.loads(mplan_res.stdout)

    all_kernels: dict[str, tuple[str, dict, list]] = {}
    for stem, mf_txt, cb_bytes in built:
        mf_map = parse_manifest(mf_txt)
        txt_map = parse_cubin_text_sections(cb_bytes)
        for kname, meta in mf_map.items():
            all_kernels[kname] = (stem, meta, txt_map.get(kname, []))
    return all_kernels, model_plan


import fnmatch
import re


def _parse_bundle_selects(root: pathlib.Path) -> tuple[dict[str, list[str]], list[str]]:
    fam_txt = (root / "skl2" / "models" / "families.skl2").read_text(encoding="utf-8")
    con_txt = (root / "skl2" / "stdlib" / "concepts.skl2").read_text(encoding="utf-8")
    std_pats: list[str] = []
    for m in re.finditer(r"bundle_select\s*=\s*\[([^\]]*)\]", con_txt):
        std_pats.extend(re.findall(r'"([^"]+)"', m.group(1)))
    model_pats: dict[str, list[str]] = {}
    for m in re.finditer(r"model\s+(\w+)\s+extends\s+[^{]+\{([^}]*)\}", fam_txt, re.S):
        mname, body = m.group(1), m.group(2)
        bs = re.search(r"bundle_select\s*=\s*\[([^\]]*)\]", body)
        pats = list(std_pats)
        if bs:
            pats.extend(re.findall(r'"([^"]+)"', bs.group(1)))
        elif mname.startswith("qwen38"):
            pats.extend(["qwen_*", "hc_*", "ple_*", "moe_*", "index_*", "ngram_*"])
        model_pats[mname] = pats
    return model_pats, std_pats


def _match_patterns(kname: str, pats: list[str]) -> bool:
    matched = False
    for p in pats:
        if p.startswith("!"):
            if fnmatch.fnmatchcase(kname, p[1:]):
                matched = False
        elif fnmatch.fnmatchcase(kname, p):
            matched = True
    return matched


def compute_cmetric_report(root: pathlib.Path = ROOT, arch: str = "sm121") -> dict:
    skl2c_bin = root / "build" / "skl2c"
    if not skl2c_bin.exists():
        subprocess.run(["make", "-s", "build/skl2c"], cwd=root, check=True)
    cache_dir = root / "build" / "cmetric_cache"
    all_kernels, _model_plan = compile_and_load_all(skl2c_bin, cache_dir, arch=arch)
    model_pats, _std_pats = _parse_bundle_selects(root)

    # Map each kernel to the sum of RAIS fleet model weights selecting it via bundle_select.
    all_knames = list(all_kernels.keys())
    kernel_model_wt: dict[str, float] = {k: 0.002 for k in all_knames}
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
    for kname, (stem, meta, insns) in all_kernels.items():
        cat = classify_kernel(kname, stem)
        rec = score_kernel_sass(kname, cat, meta, insns, arch=arch)
        rec["file"] = f"{stem}.skl2"
        # Weight hot-loop kernels higher than tiny setup/epilogue helpers within the same category.
        loop_factor = 1.0 + 0.12 * math.sqrt(max(0, rec["loop_insns"]))
        eff_wt = kernel_model_wt[kname] * loop_factor
        rec["model_wt"] = eff_wt
        scored[kname] = rec
        cat_buckets[cat].append((eff_wt, rec))

    cat_summary: dict[str, dict] = {}
    blended_cmetric = 0.0
    blended_aspects = [0.0] * 5
    for cat, cw in CATEGORY_WEIGHTS.items():
        items = cat_buckets[cat]
        wsum = sum(w for w, _ in items) or 1.0
        cat_cm = sum(w * r["cmetric"] for w, r in items) / wsum
        cat_asp = [
            100.0 * (sum(w * r["aspects"][i] for w, r in items) / wsum) / CUDA_RAW_ANCHOR[cat]
            for i in range(5)
        ]
        cat_summary[cat] = {
            "weight": cw,
            "kernel_count": len(items),
            "cmetric": round(cat_cm, 2),
            "aspects_cmetric": [round(x, 2) for x in cat_asp],
        }
        blended_cmetric += cw * cat_cm
        for i in range(5):
            blended_aspects[i] += cw * cat_asp[i]

    # Rank top hill-climb opportunities by fleet-runtime-weighted headroom to 110.0!
    opportunities = []
    for cat, cw in CATEGORY_WEIGHTS.items():
        items = cat_buckets[cat]
        wsum = sum(w for w, _ in items) or 1.0
        for w, r in items:
            eff_share = cw * (w / wsum)
            delta_to_110 = max(0.0, 110.0 - r["cmetric"]) * eff_share
            opportunities.append((delta_to_110, eff_share, r))
    opportunities.sort(key=lambda t: t[0], reverse=True)

    occ_key = f"{arch}_occupancy"
    return {
        "arch": arch,
        "cmetric": round(blended_cmetric, 2),
        "target_cuda_parity": 100.0,
        "target_skl2_goal": 110.0,
        "kernel_count": len(scored),
        "aspects_cmetric": {
            "cycle_efficiency": round(blended_aspects[0], 2),
            "memory_overlap": round(blended_aspects[1], 2),
            occ_key: round(blended_aspects[2], 2),
            "tensor_core_and_udp": round(blended_aspects[3], 2),
            "sync_and_pdl": round(blended_aspects[4], 2),
        },
        "categories": cat_summary,
        "top_opportunities": [
            {
                "kernel": r["kernel"],
                "file": r["file"],
                "category": r["category"],
                "cmetric": round(r["cmetric"], 2),
                "headroom_pts_to_110": round(d110, 4),
                "regs": r["regs"],
                "active_warps": r["active_warps"],
                "insns": r["insns"],
                "mov_r_wt": r["mov_r_wt"],
                "avg_mem_dist": r["avg_mem_dist"],
                "sbs": r["sbs"],
                "udp_ops": r["udp_ops"],
                "ldc_s2r": r["ldc_s2r"],
            }
            for d110, _sh, r in opportunities[:25]
        ],
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Compute inference-weighted SKL2 CUDA-parity metric (cmetric: 100 = CUDA).")
    ap.add_argument("--arch", default="sm121", choices=("sm120", "sm121"), help="Target Blackwell architecture (sm120 or sm121)")
    ap.add_argument("--json", action="store_true", help="Emit machine-readable JSON report")
    ap.add_argument("--top", type=int, default=15, help="Number of highest-ROI kernel opportunities to display")
    args = ap.parse_args(argv)

    rep = compute_cmetric_report(ROOT, arch=args.arch)
    if args.json:
        print(json.dumps(rep, indent=2))
        return 0

    print(f"SKL2 Balanced CUDA-Parity Metric (cmetric): {rep['cmetric']:.2f}  [100.0 = CUDA Wave-9 52.15 RAIS | 110.0 = +10% target]")
    print(f"Compiled {args.arch.upper()} Kernels Scored: {rep['kernel_count']}")
    print("\nAspect Breakdown (100 = CUDA):")
    for k, v in rep["aspects_cmetric"].items():
        print(f"  {k:24s}: {v:6.2f}")
    print("\nCategory Breakdown (weighted by inference runtime share):")
    for cat, info in rep["categories"].items():
        a = info["aspects_cmetric"]
        print(
            f"  {cat:24s} (wt {100*info['weight']:4.0f}%, n={info['kernel_count']:4d}): cmetric={info['cmetric']:6.2f}"
            f"  [cyc={a[0]:5.1f} mem={a[1]:5.1f} occ={a[2]:5.1f} tc/udp={a[3]:5.1f} sync={a[4]:5.1f}]"
        )
    print(f"\nTop {args.top} Hill-Climb Opportunities (ranked by fleet-weighted cmetric gain toward 110):")
    for i, op in enumerate(rep["top_opportunities"][: args.top], 1):
        print(
            f"  {i:2d}. {op['kernel']:42s} ({op['file']:16s}) cm={op['cmetric']:5.1f} "
            f"+{op['headroom_pts_to_110']:.3f}pt | regs={op['regs']:3d} warps={op['active_warps']:2d} "
            f"insns={op['insns']:4d} mov={op['mov_r_wt']:5.1f} mem_d={op['avg_mem_dist']:5.1f} sb={op['sbs']} udp={op['udp_ops']}/{op['udp_ops']+op['ldc_s2r']}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
