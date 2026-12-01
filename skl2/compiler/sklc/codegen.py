import os
import re
import sys

_SKL2C_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "skl2c")
if _SKL2C_DIR not in sys.path:
    sys.path.append(_SKL2C_DIR)

import isa_sm121 as isa
from cubin_elf import KernelImage
from skl2_frontend import Skl2CompileError, try_eval_meta as try_eval_const

TYPE_REGS = {"u8": 1, "u16": 1, "u32": 1, "i32": 1, "f32": 1, "u64": 2, "u32x2": 2, "f32x2": 2, "u32x4": 4, "f32x4": 4, "u32x8": 8}
TYPE_ALIGN = {"u8": 1, "u16": 1, "u32": 1, "i32": 1, "f32": 1, "u64": 2, "u32x2": 2, "f32x2": 2, "u32x4": 4, "f32x4": 4, "u32x8": 4}
PARAM_SPEC = {"u8": ("u8", 1, 1), "u16": ("u16", 2, 2), "u32": ("u32", 4, 4), "i32": ("i32", 4, 4), "f32": ("f32", 4, 4), "u64": ("u64", 8, 8)}
LOAD_CALLS = {
    "ldg256_stream": ("u32x8", "256_ef"), "ldg256_persist": ("u32x8", "256_el"), "ldg256_default": ("u32x8", "256_def"), "ldg256_sys": ("u32x8", "256_sys"),
    "ldg128_stream": ("u32x4", "128_ef"), "ldg128_persist": ("u32x4", "128_const"), "ldg128_sys": ("u32x4", "128_sys"),
    "ldg64_stream": ("u32x2", "64_ef"), "ldg64_persist": ("u32x2", "64_const"),
    "ldg64_u64": ("u64", "64_ef"), "ldg64_sys": ("u64", "64_sys"), "ldg64_gpu": ("u64", "64_gpu"),
    "ldg64_acq_sys": ("u64", "64_acq_sys"), "ldg64_acq_gpu": ("u64", "64_acq_gpu"),
    "ldg32_stream": ("u32", "32_ef"), "ldg32_persist": ("u32", "32_const"), "ldg32_sys": ("u32", "32_sys"), "ldg32_acq_sys": ("u32", "32_acq_sys"),
    "ldg16_stream": ("u32", "16_ef"), "ldg16_persist": ("u32", "16_const"), "ldg16_sys": ("u32", "16_sys"),
    "ldg8_stream": ("u32", "8_ef"), "ldg8_persist": ("u32", "8_const"), "ldg8_sys": ("u32", "8_sys"),
}
LDG_SPEC = {
    "128_ef": (isa.LDG_W_128, isa.CACHE_EF), "128_const": (isa.LDG_W_128, isa.CACHE_CONSTANT), "128_sys": (isa.LDG_W_128, isa.CACHE_STRONG_SYS),
    "64_ef": (isa.LDG_W_64, isa.CACHE_EF), "64_const": (isa.LDG_W_64, isa.CACHE_CONSTANT),
    "64_sys": (isa.LDG_W_64, isa.CACHE_STRONG_SYS), "64_gpu": (isa.LDG_W_64, isa.CACHE_STRONG_GPU),
    "64_acq_sys": (isa.LDG_W_64, isa.CACHE_STRONG_SYS), "64_acq_gpu": (isa.LDG_W_64, isa.CACHE_STRONG_GPU),
    "32_ef": (isa.LDG_W_32, isa.CACHE_EF), "32_const": (isa.LDG_W_32, isa.CACHE_CONSTANT),
    "32_sys": (isa.LDG_W_32, isa.CACHE_STRONG_SYS), "32_acq_sys": (isa.LDG_W_32, isa.CACHE_STRONG_SYS),
    "16_ef": (isa.LDG_W_U16, isa.CACHE_EF), "16_const": (isa.LDG_W_U16, isa.CACHE_CONSTANT), "16_sys": (isa.LDG_W_U16, isa.CACHE_STRONG_SYS),
    "8_ef": (isa.LDG_W_U8, isa.CACHE_EF), "8_const": (isa.LDG_W_U8, isa.CACHE_CONSTANT), "8_sys": (isa.LDG_W_U8, isa.CACHE_STRONG_SYS),
}
STG_SPEC = {
    "stg128": (isa.STG_W_128, isa.STG_CACHE_DEFAULT), "stg128_stream": (isa.STG_W_128, isa.STG_CACHE_EF), "stg128_sys": (isa.STG_W_128, isa.STG_CACHE_STRONG_SYS),
    "stg64": (isa.STG_W_64, isa.STG_CACHE_DEFAULT), "stg64_sys": (isa.STG_W_64, isa.STG_CACHE_STRONG_SYS), "stg64_gpu": (isa.STG_W_64, isa.STG_CACHE_STRONG_GPU),
    "stg32": (isa.STG_W_32, isa.STG_CACHE_DEFAULT), "stg32_stream": (isa.STG_W_32, isa.STG_CACHE_EF), "stg32_sys": (isa.STG_W_32, isa.STG_CACHE_STRONG_SYS),
    "stg16": (isa.STG_W_U16, isa.STG_CACHE_DEFAULT), "stg16_sys": (isa.STG_W_U16, isa.STG_CACHE_STRONG_SYS),
    "stg8": (isa.STG_W_U8, isa.STG_CACHE_DEFAULT), "stg8_sys": (isa.STG_W_U8, isa.STG_CACHE_STRONG_SYS),
}
STORE_CALLS = set(STG_SPEC) | {"stg256", "stg256_sys", "sts32", "sts64", "sts128", "sts32_addr", "sts128_addr", "dyn_sts32", "dyn_sts128"}
SR_CALLS = ("ctaid_x", "ctaid_y", "ctaid_z", "tid_x", "lane_id", "ntid_x", "ntid_y", "grid_x", "grid_y", "warp_id")
SR_S2R = {"ctaid_x": isa.SR_CTAID_X, "ctaid_y": isa.SR_CTAID_Y, "ctaid_z": isa.SR_CTAID_Z, "tid_x": isa.SR_TID_X, "lane_id": isa.SR_LANEID}
SR_LDC = {"ntid_x": isa.C0_NTID_X, "ntid_y": isa.C0_NTID_Y, "grid_x": isa.C0_NCTAID_X, "grid_y": isa.C0_NCTAID_Y}
CMP_MAP = {"<": isa.CMP_LT, "==": isa.CMP_EQ, "<=": isa.CMP_LE, ">": isa.CMP_GT, "!=": isa.CMP_NE, ">=": isa.CMP_GE}
FIELD_IDX = {"x": 0, "y": 1, "z": 2, "w": 3}
PACK_TYPES = {"pack_u32x2": "u32x2", "pack_u32x4": "u32x4", "pack_f32x4": "f32x4", "pack_u32x8": "u32x8"}
SHFL_ENC = {"shfl_xor": isa.encode_shfl_bfly, "shfl_down": isa.encode_shfl_down, "shfl_up": isa.encode_shfl_up}
STMT_BASE_LEN = {"shared": 4, "return": 1, "break": 1, "unroll": 5, "decl": 5, "assign": 4, "expr": 2, "if": 4, "for": 8, "pipeline_for": 8, "while": 3}
INTRINSIC_ARITY = {
    **{n: (0, 0) for n in (*SR_CALLS, "pdl_wait", "acqbulk", "pdl_release", "preexit", "membar_sys", "membar_all_sys", "membar_all_gpu", "membar_gpu", "errbar", "cctl_ivall", "globaltimer_u64", "ldgdepbar", "cluster_sync", "barrier", "dyn_smem_base")},
    **{n: (1, 1) for n in (*LOAD_CALLS, "ballot", "popc", "brev", "ctz", "bswap32", "bswap64", "nanosleep", "u64_lo", "u64_hi", "u32_to_u64", "ldsm_x4", "ldsm_x4_t", "ldsm_x2", "lds32_addr", "lds8_addr", "lds128_addr", "depbar_le", "dyn_lds32", "dyn_lds32_f32", "dyn_lds32_bf32", "dyn_lds128", "dyn_lds128_f32", "lo_u32x2", "hi_u32x2", "smem_base", "fabsf", "rcp", "rsqrt", "exp2_ftz", "lg2_ftz", "sin_ftz", "cos_ftz", "expf_fast", "silu", "u32_to_f32", "u32_as_f32", "f32_as_u32", "bf16_lo", "bf16_to_f32", "bf16_hi", "f32_to_bf16", "cvt_e2m1x2_f32x2", "cvt_e4m3x4_f32x4", "e4m3_to_f32", "ue4m3_to_f32", "ue8m0_to_f32", "pow2_ceil_e8m0_bits", "warp_sum", "warp_max", "oct_sum", "oct_max", "quad_max", "quad_sum")},
    **{n: (2, 2) for n in (*STG_SPEC, "stg256", "stg256_sys", "stg64_rel_sys", "stg64_rel_gpu", "stg32_rel_sys", "sts32_addr", "sts128_addr", "dyn_sts32", "dyn_sts128", "atomg_add_u64", "atomg_max_u64", "atomg_add_u32", "atomg_max_u32", "atomg_exch_u32", "u64_pack", "mul_wide_u32", "shfl_idx_u64", "shfl_xor_u64", "ldgsts128_addr", "ldgsts32", "param_u32", "param_f32", "param_u64", "lds128", "lds64", "lds32", "maxf", "minf", "fmul_rz", "pack_bf16x2", "cvt_f32x2_e4m3x2", "pack_u16x2", "cvt_e2m1x4_f32x4", "pack_u32x2", "shfl_xor", "shfl_down", "shfl_up", "shfl_idx")},
    **{n: (3, 3) for n in ("sts32", "sts64", "sts128", "atomg_cas_u64", "ldgsts128", "ldgsts128_z", "prmt_i", "hmma16816_bf16", "hmma1688_tf32", "cluster_lds32", "ptr_add", "fma")},
    "pack_u32x4": (4, 4), "pack_f32x4": (4, 4), "pack_u32x8": (8, 8),
    "qmma_mxf8_e4m3": (5, 7), "qmma_mxf8_e2m1": (5, 7), "omma_mxf4": (5, 7), "prefetch_l2": (1, 3),
}


class Val:
    __slots__ = ("vtype", "regs", "is_temp", "unset_mask")
    def __init__(self, vtype, regs, is_temp=False, unset_mask=0):
        self.vtype, self.regs, self.is_temp, self.unset_mask = vtype, tuple(regs), is_temp, unset_mask
    @property
    def r0(self):
        return self.regs[0]


class Op:
    def __init__(
        self, encoder, reads=(), writes=(), ureads=(), uwrites=(), preads=(), pwrites=(),
        var_lat=False, is_branch=False, is_exit=False, is_bar=False, is_store=False,
        target_label=None, label=None, fixed_lat=5, pipe="gen", mem_addr_reads=(),
        forced_wr=None, forced_wait=0, batch_id=None,
    ):
        self.encoder = encoder
        self.reads = {r for r in reads if r != isa.RZ}
        self.writes = {r for r in writes if r != isa.RZ}
        self.ureads = {u for u in ureads if u != isa.URZ}
        self.uwrites = {u for u in uwrites if u != isa.URZ}
        self.preads = {p for p in preads if p != isa.PT}
        self.pwrites = {p for p in pwrites if p != isa.PT}
        self.var_lat, self.is_branch, self.is_exit, self.is_bar, self.is_store = var_lat, is_branch, is_exit, is_bar, is_store
        self.target_label, self.label, self.fixed_lat, self.pipe = target_label, label, fixed_lat, pipe
        self.mem_addr_reads = {r for r in mem_addr_reads if r != isa.RZ}
        self.forced_wr, self.forced_wait, self.batch_id = forced_wr, forced_wait, batch_id
        self.wr, self.rd, self.wait, self.stall = 7, 7, 0, 1


class RegAlloc:
    def __init__(self, max_regs=248):
        self.max_regs, self.used, self.peak, self.tick, self.free_tick = max_regs, set(), 0, 0, {}

    def alloc(self, count, align=1, prefer_lru=False, avoid=()):
        if prefer_lru and self.peak >= count:
            avoid_set = set(avoid)
            best, best_key, r = None, None, 0
            while r + count <= self.peak:
                if r % align == 0 and all((r + k) not in self.used for k in range(count)):
                    key = (1 if any((r + k) in avoid_set for k in range(count)) else 0, max(self.free_tick.get(r + k, 0) for k in range(count)), r)
                    if best_key is None or key < best_key:
                        best_key, best = key, r
                r += align
            if best is not None and (best_key[0] == 0 or self.peak + count > self.max_regs):
                self.used.update(range(best, best + count))
                return tuple(range(best, best + count))
        r = 0
        while r + count <= self.max_regs:
            if r % align == 0 and all((r + k) not in self.used for k in range(count)):
                if avoid and any((r + k) in avoid for k in range(count)):
                    r += align
                    continue
                self.used.update(range(r, r + count))
                if r + count > self.peak:
                    self.peak = r + count
                return tuple(range(r, r + count))
            r += align
        if avoid:
            return self.alloc(count, align=align, prefer_lru=False, avoid=())
        raise RuntimeError(f"register allocator exhausted (need {count} aligned {align}, peak {self.peak})")

    def free(self, regs):
        self.tick += 1
        for r in regs:
            self.used.discard(r)
            self.free_tick[r] = self.tick


class KernelCompiler:
    def __init__(self, kdef, consts, strict_reg_budget=False):
        self.kdef, self.consts, self.strict_reg_budget = kdef, dict(consts), strict_reg_budget
        self.file, self.cur_line = kdef.get("file", "<input>"), kdef.get("line", 1)
        self.reg_arrays = kdef.get("reg_arrays", {})
        self.cluster_dims = kdef.get("cluster")
        self.alloc, self.ops, self.scopes, self.smem, self.smem_bytes = RegAlloc(), [], [{}], {}, (0x400 if self.cluster_dims else 0)
        self.barriers = self.bssy_depth = self.label_counter = self.batch_counter = self._zpred = 0
        self.has_preexit, self.epilogue_label = False, None
        self.ur_desc = 4
        self.ur_mma_sel = 6
        self.ur_cga = 8 if self.cluster_dims else isa.URZ
        self.cached_sr, self.param_offsets, self.param_meta, self.param_loaded = {}, {}, [], {}
        self.temp_stack, self.recent_mem_addr, self.assigned_vars, self.loop_end_stack = [], set(), set(), []
        off = 0
        for p in kdef["params"]:
            if p["type"] == "blob":
                pkind, palign, pbytes, vtype = "b8", int(p["blob_align"]), int(p["blob_bytes"]), "blob"
            elif p["is_ptr"]:
                pkind, palign, pbytes, vtype = "ptr", 8, 8, "u64"
            else:
                pkind, palign, pbytes = PARAM_SPEC[p["type"]]
                vtype = p["type"]
            off = (off + palign - 1) // palign * palign
            self.param_offsets[p["name"]] = (isa.C0_PARAM_BASE + off, vtype, pbytes)
            self.param_meta.append((p["name"], pkind, palign, pbytes))
            off += pbytes

    def _err(self, code, msg):
        return Skl2CompileError(code, msg, self.file, self.cur_line)

    def _check_arity(self, name, args):
        if name not in INTRINSIC_ARITY:
            raise self._err("E_INTRINSIC", f"unknown intrinsic {name!r}")
        lo, hi = INTRINSIC_ARITY[name]
        if not (lo <= len(args) <= hi):
            exp = f"{lo}" if lo == hi else f"{lo}..{hi}"
            raise self._err("E_ARG_COUNT", f"intrinsic {name}() expects {exp} argument(s), got {len(args)}")

    def _const_int(self, expr, what):
        v = try_eval_const(expr, self.consts)
        if v is None or isinstance(v, float):
            raise self._err("E_CONST", f"{what} must be a compile-time integer constant")
        return int(v)

    def _body_has_call(self, node, names):
        if isinstance(node, list): return any(self._body_has_call(x, names) for x in node)
        if not isinstance(node, tuple) or not node: return False
        if node[0] == "call" and node[1] in names: return True
        return any(self._body_has_call(x, names) for x in node[1:])

    def new_label(self, prefix="L"):
        self.label_counter += 1
        return f"{prefix}_{self.label_counter}"

    def emit(self, op):
        self.ops.append(op)
        return op

    def emit_label(self, name):
        self.ops.append(Op(None, label=name))

    def all_live_regs(self):
        live = set()
        for frame in self.scopes:
            for v in frame.values(): live.update(v.regs)
        for v in self.param_loaded.values(): live.update(v.regs)
        for v in self.cached_sr.values(): live.update(v.regs)
        for frame in self.temp_stack:
            for v in frame: live.update(v.regs)
        return live

    def free_if_unreferenced(self, regs):
        live = self.all_live_regs()
        dead = [r for r in regs if r not in live]
        if dead:
            self.alloc.free(dead)

    def _smem_lookup(self, arg):
        if arg[0] != "ident" or arg[1] not in self.smem: raise self._err("E_UNDEF", f"undefined shared array {arg}")
        return self.smem[arg[1]]

    def alloc_val(self, vtype, temp=False, avoid=()):
        try: regs = self.alloc.alloc(TYPE_REGS[vtype], TYPE_ALIGN[vtype], prefer_lru=temp, avoid=avoid)
        except RuntimeError as e: raise self._err("E_REG_SPILL", str(e)) from e
        v = Val(vtype, regs, is_temp=temp)
        if temp: self.temp_stack[-1].append(v)
        return v

    def dst_for(self, vtype, hint_dst, any_scalar=False, non_f32=False):
        if hint_dst is not None:
            if any_scalar and len(hint_dst.regs) == 1: return hint_dst
            if non_f32 and len(hint_dst.regs) == 1 and hint_dst.vtype != "f32": return hint_dst
            if not any_scalar and not non_f32 and hint_dst.vtype == vtype: return hint_dst
        return self.alloc_val(vtype, temp=True)

    def push_temps(self): self.temp_stack.append([])
    def pop_temps(self, keep=None):
        keep_regs = set(keep.regs) if keep is not None else set()
        popped = self.temp_stack.pop()
        if not popped: return
        live = self.all_live_regs() | keep_regs
        for v in popped:
            dead = [r for r in v.regs if r not in live]
            if dead: self.alloc.free(dead)

    def push_scope(self): self.scopes.append({})
    def pop_scope(self):
        for v in self.scopes.pop().values(): self.free_if_unreferenced(v.regs)

    def lookup_var(self, name):
        for frame in reversed(self.scopes):
            if name in frame: return frame[name]
        return None

    def bind_var(self, name, val): self.scopes[-1][name] = val

    def get_param(self, name):
        if name in self.param_loaded: return self.param_loaded[name]
        c_off, vtype, pbytes = self.param_offsets[name]
        v = self.alloc_val(vtype, temp=False)
        width = 64 if pbytes == 8 else 32
        self.emit(Op(lambda wr, rd, wait, stall, r=v.r0, o=c_off, w=width: isa.encode_ldc(r, o, width=w, wr=wr, stall=stall, wait=wait), writes=v.regs, var_lat=True))
        self.param_loaded[name] = v
        return v

    def get_sr(self, key):
        if key in self.cached_sr: return self.cached_sr[key]
        if key in SR_S2R:
            v = self.alloc_val("u32", temp=False)
            self.emit(Op(lambda wr, rd, wait, stall, r=v.r0, s=SR_S2R[key]: isa.encode_s2r(r, s, wr=wr, stall=stall, wait=wait), writes=v.regs, var_lat=True))
        elif key in SR_LDC:
            v = self.alloc_val("u32", temp=False)
            self.emit(Op(lambda wr, rd, wait, stall, r=v.r0, o=SR_LDC[key]: isa.encode_ldc(r, o, width=32, wr=wr, stall=stall, wait=wait), writes=v.regs, var_lat=True))
        elif key == "warp_id":
            tid = self.get_sr("tid_x")
            v = self.alloc_val("u32", temp=False)
            self.emit(Op(lambda wr, rd, wait, stall, d=v.r0, s=tid.r0: isa.encode_shf_r_u32_hi_i(d, 5, s, stall=stall, wait=wait), reads=(tid.r0,), writes=v.regs))
        else:
            raise ValueError(f"unknown sr: {key}")
        self.cached_sr[key] = v
        return v

    def collect_uses(self, node, used_idents, used_srs):
        if isinstance(node, list):
            for x in node: self.collect_uses(x, used_idents, used_srs)
            return
        if not isinstance(node, tuple) or not node: return
        tag = node[0]
        if tag == "ident":
            used_idents.add(node[1])
            return
        if tag == "call" and node[1] in SR_CALLS:
            used_srs.add(node[1])
            if node[1] == "warp_id": used_srs.add("tid_x")
        for item in node[1:]: self.collect_uses(item, used_idents, used_srs)

    def collect_assigned(self, node, assigned):
        if isinstance(node, list):
            for x in node: self.collect_assigned(x, assigned)
            return
        if not isinstance(node, tuple) or not node: return
        tag = node[0]
        if tag == "assign":
            lhs = node[2]
            while isinstance(lhs, tuple) and lhs[0] in ("index", "field"): lhs = lhs[1]
            if isinstance(lhs, tuple) and lhs[0] == "ident": assigned.add(lhs[1])
        elif tag in ("for", "pipeline_for"):
            assigned.add(node[3])
        for item in node[1:]: self.collect_assigned(item, assigned)

    def compile(self):
        self.emit(Op(lambda wr, rd, wait, stall, u=self.ur_desc: isa.encode_ldcu(u, isa.C0_GLOBAL_DESC, width=64, wr=wr, stall=stall, wait=wait), uwrites=(self.ur_desc, self.ur_desc + 1), var_lat=True))
        if self.cluster_dims:
            self.emit(Op(lambda wr, rd, wait, stall, u=self.ur_cga: isa.encode_s2ur(u, isa.SR_CGA_CTAID, wr=wr, stall=stall, wait=wait), uwrites=(self.ur_cga,), var_lat=True))
            self.emit(Op(lambda wr, rd, wait, stall, u=self.ur_cga: isa.encode_ulea_shl(u, u, isa.URZ, 24, stall=stall, wait=wait), ureads=(self.ur_cga,), uwrites=(self.ur_cga,), fixed_lat=6))
        body = self.kdef["body"]
        self.has_preexit = bool(self.kdef.get("pdl")) or self._body_has_call(body, ("preexit", "pdl_release"))
        if self.has_preexit: self.epilogue_label = self.new_label("EPILOGUE")
        self.assigned_vars = set()
        self.collect_assigned(body, self.assigned_vars)
        first_param, last_param, first_sr, last_sr, last_var = {}, {}, {}, {}, {}
        for idx, st in enumerate(body):
            ui, us = set(), set()
            self.collect_uses(st, ui, us)
            for name in ui:
                if name in self.param_offsets:
                    first_param.setdefault(name, idx)
                    last_param[name] = idx
                else:
                    last_var[name] = idx
            for sr in us:
                first_sr.setdefault(sr, idx)
                last_sr[sr] = idx
        for idx, st in enumerate(body):
            for p in self.kdef["params"]:
                if p["type"] != "blob" and first_param.get(p["name"]) == idx: self.get_param(p["name"])
            for sr in SR_CALLS:
                if first_sr.get(sr) == idx: self.get_sr(sr)
            self.compile_stmt(st)
            for pname in list(self.param_loaded):
                if last_param.get(pname, -1) == idx: self.free_if_unreferenced(self.param_loaded.pop(pname).regs)
            for sr in list(self.cached_sr):
                if last_sr.get(sr, -1) == idx: self.free_if_unreferenced(self.cached_sr.pop(sr).regs)
            for vname in list(self.scopes[0]):
                if last_var.get(vname, -1) <= idx: self.free_if_unreferenced(self.scopes[0].pop(vname).regs)
        if self.has_preexit:
            self.emit_label(self.epilogue_label)
            self.emit(Op(lambda wr, rd, wait, stall: isa.encode_preexit(stall=max(stall, 8), wait=wait), is_bar=True))
        self.emit(Op(lambda wr, rd, wait, stall: isa.encode_exit(stall=stall, wait=wait), is_exit=True))
        insns = self.schedule_and_encode()
        max_r = max((r for op in self.ops for r in (op.reads | op.writes) if r != isa.RZ), default=-1)
        needed_regs = (max(max(max_r + 1, 0) + 2, 16) + 1) & ~1
        if self.strict_reg_budget and needed_regs > self.kdef["regs"]:
            self.cur_line = self.kdef.get("line", 1)
            raise self._err("E_REG_SPILL", f"kernel {self.kdef['name']} requires {needed_regs} registers (peak R{max_r}), exceeding declared budget {self.kdef['regs']}")
        reg_count = (max(self.kdef["regs"], needed_regs) + 1) & ~1
        return KernelImage(name=self.kdef["name"], insns=insns, params=self.param_meta, registers=reg_count, max_threads=self.kdef["block"], barriers=self.barriers, smem_bytes=self.smem_bytes, stack_bytes=0, cluster_dims=self.cluster_dims)

    def compile_stmts(self, stmts):
        for st in stmts: self.compile_stmt(st)

    def compile_scoped_stmts(self, stmts):
        last_local = {}
        for idx, st in enumerate(stmts):
            ui, us = set(), set()
            self.collect_uses(st, ui, us)
            for name in ui: last_local[name] = idx
        for idx, st in enumerate(stmts):
            self.compile_stmt(st)
            frame = self.scopes[-1]
            for vname in list(frame):
                if last_local.get(vname, -1) <= idx: self.free_if_unreferenced(frame.pop(vname).regs)

    def compile_stmt(self, st):
        kind = st[0]
        blen = STMT_BASE_LEN.get(kind)
        if blen is not None and len(st) == blen + 1 and isinstance(st[-1], int):
            self.cur_line, st = st[-1], st[:-1]
        if kind == "shared":
            _, vtype, name, size_expr = st
            count, elem_bytes = self._const_int(size_expr, f"shared array {name} size"), 4 * TYPE_REGS[vtype]
            align = max(4, elem_bytes)
            off = (self.smem_bytes + align - 1) // align * align
            self.smem[name] = (off, vtype, elem_bytes, count)
            self.smem_bytes = off + count * elem_bytes
        elif kind == "return":
            if self.has_preexit:
                self.emit(Op(lambda delta, wr, rd, wait, stall: isa.encode_bra(delta, stall=stall, wait=wait), is_branch=True, target_label=self.epilogue_label))
            else:
                self.emit(Op(lambda wr, rd, wait, stall: isa.encode_exit(stall=stall, wait=wait), is_exit=True))
        elif kind == "unroll":
            _, var, start_e, end_e, body = st
            s_val, e_val = self._const_int(start_e, "unroll start"), self._const_int(end_e, "unroll end")
            had_old, old_val = var in self.consts, self.consts.get(var)
            for idx in range(s_val, e_val):
                self.consts[var] = idx
                self.push_scope()
                self.compile_stmts(body)
                self.pop_scope()
            if had_old: self.consts[var] = old_val
            else: self.consts.pop(var, None)
        elif kind == "decl":
            _, _, vtype, name, init = st
            if init is not None and name not in self.assigned_vars and init[0] == "call" and init[1] in SR_CALLS and vtype == "u32":
                self._check_arity(init[1], init[2])
                self.bind_var(name, self.get_sr(init[1]))
                return
            v = self.alloc_val(vtype, temp=False)
            v.unset_mask = ((1 << len(v.regs)) - 1) if init is None else 0
            self.bind_var(name, v)
            if init is not None:
                self.push_temps()
                self.eval_into(init, v)
                self.pop_temps(keep=v)
        elif kind == "assign":
            self.push_temps()
            self.compile_assign(st[1], st[2], st[3])
            self.pop_temps()
        elif kind == "expr":
            self.push_temps()
            self.eval_expr(st[1])
            self.pop_temps()
        elif kind == "if":
            _, cond, then_body, else_body = st
            cval = try_eval_const(cond, self.consts)
            if cval is not None:
                self.push_scope()
                self.compile_scoped_stmts(then_body if cval else else_body)
                self.pop_scope()
            else:
                self.compile_runtime_if(cond, then_body, else_body)
        elif kind in ("for", "pipeline_for"):
            self.compile_for(st, pipelined=(kind == "pipeline_for"))
        elif kind == "while":
            self.compile_while(st[1], st[2])
        elif kind == "break":
            if not self.loop_end_stack: raise self._err("E_BREAK", "break statement outside of loop")
            if self.loop_end_stack[-1] == "__PIPELINE__": raise self._err("E_PIPELINE_BREAK", "break is not allowed inside pipeline for")
            self.emit(Op(lambda delta, wr, rd, wait, stall: isa.encode_bra(delta, stall=stall, wait=wait), is_branch=True, target_label=self.loop_end_stack[-1]))
        else:
            raise self._err("E_UNSUPPORTED_OP", f"unsupported statement kind {kind!r}")

    def _begin_bssy(self):
        if self.bssy_depth >= 16:
            raise self._err("E_SYNC_DEPTH", f"control-flow reconvergence depth exceeds SM121 limit (16) in kernel {self.kdef['name']}")
        lbl, bar = self.new_label("RECONV"), self.bssy_depth
        self.bssy_depth += 1
        self.emit(Op(lambda delta, wr, rd, wait, stall, b=bar: isa.encode_bssy(delta, bar=b, stall=stall, wait=wait), is_branch=True, target_label=lbl))
        return bar, lbl

    def _end_bssy(self, lbl_end, bar, lbl_reconv):
        self.emit_label(lbl_end)
        if bar is not None:
            self.emit(Op(lambda wr, rd, wait, stall, b=bar: isa.encode_bsync(bar=b, stall=stall, wait=wait), is_bar=True))
            self.emit_label(lbl_reconv); self.bssy_depth -= 1

    def _snapshot_unset(self):
        return {id(v): (v, v.unset_mask) for frame in self.scopes for v in frame.values()}

    def _restore_unset(self, snap):
        for v, m in snap.values():
            v.unset_mask = m

    def _stmts_always_exit(self, stmts):
        for st in stmts:
            kind = st[0]
            if kind in ("return", "break"):
                return True
            if kind == "if":
                cval = try_eval_const(st[1], self.consts)
                if cval is not None:
                    if self._stmts_always_exit(st[2] if cval else st[3]):
                        return True
                elif st[3] and self._stmts_always_exit(st[2]) and self._stmts_always_exit(st[3]):
                    return True
        return False

    def _expr_has_load(self, e):
        if isinstance(e, list): return any(self._expr_has_load(x) for x in e)
        if not isinstance(e, tuple): return False
        if e[0] == "call" and (e[1] in LOAD_CALLS or e[1] in ("lds32", "lds64", "lds128", "lds32_addr", "lds8_addr", "lds128_addr", "ldsm_x4", "ldsm_x4_t", "ldsm_x2", "cluster_lds32", "dyn_lds32", "dyn_lds32_f32", "dyn_lds32_bf32", "dyn_lds128", "dyn_lds128_f32", "atomg_add_u32", "atomg_max_u32", "atomg_exch_u32", "atomg_add_u64", "atomg_max_u64", "atomg_cas_u64")): return True
        return any(self._expr_has_load(x) for x in e[1:])

    def emit_branch_cond(self, cond, target, branch_if_true=True):
        if cond[0] == "bin" and cond[1] == "&&":
            if not branch_if_true:
                self.emit_branch_cond(cond[2], target, False); self.emit_branch_cond(cond[3], target, False); return
            lbl_skip = self.new_label("SC_AND")
            self.emit_branch_cond(cond[2], lbl_skip, False); self.emit_branch_cond(cond[3], target, True); self.emit_label(lbl_skip); return
        if cond[0] == "bin" and cond[1] == "||":
            if branch_if_true:
                self.emit_branch_cond(cond[2], target, True); self.emit_branch_cond(cond[3], target, True); return
            lbl_skip = self.new_label("SC_OR")
            self.emit_branch_cond(cond[2], lbl_skip, True); self.emit_branch_cond(cond[3], target, False); self.emit_label(lbl_skip); return
        self.push_temps(); pred = self.eval_cond(cond, pred=0)
        self.emit(Op(lambda delta, wr, rd, wait, stall, p=pred, n=(not branch_if_true): isa.encode_bra(delta, pred=p, neg=n, stall=stall, wait=wait), preads=(pred,), is_branch=True, target_label=target))
        self.pop_temps()

    def compile_runtime_if(self, cond, then_body, else_body):
        if len(then_body) == 1 and then_body[0][0] == "return" and not else_body:
            if self.has_preexit:
                self.emit_branch_cond(cond, self.epilogue_label, True); return
            self.push_temps(); pred = self.eval_cond(cond, pred=0)
            self.emit(Op(lambda wr, rd, wait, stall, p=pred: isa.encode_exit(pred=p, neg=False, stall=stall, wait=wait), preads=(pred,), is_exit=True))
            self.pop_temps(); return
        if len(then_body) == 1 and then_body[0][0] == "break" and not else_body:
            if not self.loop_end_stack: raise self._err("E_BREAK", "break statement outside of loop")
            if self.loop_end_stack[-1] == "__PIPELINE__": raise self._err("E_PIPELINE_BREAK", "break is not allowed inside pipeline for")
            self.emit_branch_cond(cond, self.loop_end_stack[-1], True); return
        if not else_body and len(then_body) <= 8 and all(st[0] == "expr" and st[1][0] == "call" and st[1][1] in STORE_CALLS and not self._expr_has_load(st[1]) for st in then_body):
            self.push_temps(); pred = self.eval_cond(cond, pred=0); self.pop_temps()
            for st in then_body:
                self.push_temps(); self.emit_store(st[1][1], st[1][2], pred=pred); self.pop_temps()
            return
        lbl_else, lbl_end = self.new_label("ELSE"), self.new_label("ENDIF")
        conv_bar, lbl_reconv = self._begin_bssy()
        self.emit_branch_cond(cond, lbl_else if else_body else lbl_end, False)
        pre_unset = self._snapshot_unset()
        self.push_scope(); self.compile_scoped_stmts(then_body); self.pop_scope()
        then_unset = self._snapshot_unset()
        then_exits = self._stmts_always_exit(then_body)
        if else_body:
            self._restore_unset(pre_unset)
            self.emit(Op(lambda delta, wr, rd, wait, stall: isa.encode_bra(delta, stall=stall, wait=wait), is_branch=True, target_label=lbl_end))
            self.emit_label(lbl_else); self.push_scope(); self.compile_scoped_stmts(else_body); self.pop_scope()
            else_unset = self._snapshot_unset()
            else_exits = self._stmts_always_exit(else_body)
            for vid, (v, _) in pre_unset.items():
                if then_exits and not else_exits:
                    v.unset_mask = else_unset[vid][1]
                elif else_exits and not then_exits:
                    v.unset_mask = then_unset[vid][1]
                else:
                    v.unset_mask = then_unset[vid][1] | else_unset[vid][1]
        else:
            self._restore_unset(pre_unset)
        self._end_bssy(lbl_end, conv_bar, lbl_reconv)

    def _split_smem_idx(self, idx_e, elem_bytes):
        c = try_eval_const(idx_e, self.consts)
        if c is not None: return None, int(c) * elem_bytes
        if idx_e[0] == "bin" and idx_e[1] == "+":
            lc, rc = try_eval_const(idx_e[2], self.consts), try_eval_const(idx_e[3], self.consts)
            if rc is not None: b, o = self._split_smem_idx(idx_e[2], elem_bytes); return b, o + int(rc) * elem_bytes
            if lc is not None: b, o = self._split_smem_idx(idx_e[3], elem_bytes); return b, o + int(lc) * elem_bytes
        return idx_e, 0

    def _emit_smem_store(self, base_off, elem_bytes, idx_e, val_e, pred=isa.PT, is_128=False, is_64=False):
        base_e, c_off = self._split_smem_idx(idx_e, elem_bytes)
        val, off, ub = self.eval_expr(val_e), base_off + c_off, self.ur_cga
        ur_r = (ub,) if ub != isa.URZ else ()
        if is_64 and len(val.regs) == 1: val = self._as_u64(val)
        if base_e is None:
            self.emit(Op(lambda wr, rd, wait, stall, rv=val.r0, o=off, p=pred, w=is_128, w6=is_64, u=ub: isa.encode_sts(isa.RZ, rv, offset=o, pred=p, neg=False, w128=w, w64=w6, ur_base=u, rd_bar=rd, stall=stall, wait=wait), reads=val.regs, ureads=ur_r, preads=(pred,), mem_addr_reads=val.regs, is_store=True))
        else:
            idx_v = self.eval_expr(base_e)
            if elem_bytes == 1: raddr = idx_v
            else:
                raddr = self.alloc_val("u32", temp=True)
                self.emit(Op(lambda wr, rd, wait, stall, d=raddr.r0, a=idx_v.r0, eb=elem_bytes: isa.encode_imad_i(d, a, eb, stall=stall, wait=wait), reads=(idx_v.r0,), writes=(raddr.r0,)))
            self.emit(Op(lambda wr, rd, wait, stall, ra=raddr.r0, rv=val.r0, o=off, p=pred, w=is_128, w6=is_64, u=ub: isa.encode_sts(ra, rv, offset=o, pred=p, neg=False, w128=w, w64=w6, ur_base=u, rd_bar=rd, stall=stall, wait=wait), reads=(raddr.r0, *val.regs), ureads=ur_r, preads=(pred,), mem_addr_reads=(raddr.r0, *val.regs), is_store=True))

    def _emit_smem_load(self, base_off, elem_bytes, idx_e, dst, is_128=False, is_64=False):
        enc = isa.encode_lds128 if is_128 else (isa.encode_lds64 if is_64 else isa.encode_lds)
        base_e, c_off = self._split_smem_idx(idx_e, elem_bytes)
        off, ub = base_off + c_off, self.ur_cga
        ur_r = (ub,) if ub != isa.URZ else ()
        if base_e is None:
            self.emit(Op(lambda wr, rd, wait, stall, r=dst.r0, o=off, fn=enc, u=ub: fn(r, isa.RZ, ur_base=u, offset=o, wr=wr, rd_bar=rd, stall=stall, wait=wait), ureads=ur_r, writes=dst.regs, var_lat=True))
        else:
            idx_v = self.eval_expr(base_e)
            if elem_bytes == 1: raddr = idx_v
            else:
                raddr = self.alloc_val("u32", temp=True)
                self.emit(Op(lambda wr, rd, wait, stall, r=raddr.r0, a=idx_v.r0, eb=elem_bytes: isa.encode_imad_i(r, a, eb, stall=stall, wait=wait), reads=(idx_v.r0,), writes=(raddr.r0,)))
            self.emit(Op(lambda wr, rd, wait, stall, r=dst.r0, ra=raddr.r0, o=off, fn=enc, u=ub: fn(r, ra, ur_base=u, offset=o, wr=wr, rd_bar=rd, stall=stall, wait=wait), reads=(raddr.r0,), ureads=ur_r, mem_addr_reads=(raddr.r0,), writes=dst.regs, var_lat=True))
        return dst

    def emit_store(self, name, args, pred=isa.PT):
        self._check_arity(name, args)
        if name in ("sts32_addr", "sts128_addr"):
            ra, val, ub = self.eval_expr(args[0]), self.eval_expr(args[1]), self.ur_cga
            ur_r = (ub,) if ub != isa.URZ else ()
            w128 = name == "sts128_addr"
            self.emit(Op(lambda wr, rd, wait, stall, r=ra.r0, rv=val.r0, p=pred, w=w128, u=ub: isa.encode_sts(r, rv, offset=0, pred=p, neg=False, w128=w, ur_base=u, rd_bar=rd, stall=stall, wait=wait), reads=(ra.r0, *val.regs), ureads=ur_r, preads=(pred,), mem_addr_reads=(ra.r0, *val.regs), is_store=True))
            return
        if name in ("dyn_sts32", "dyn_sts128"):
            self._emit_smem_store((self.smem_bytes + 15) & ~15, 4, args[0], args[1], pred=pred, is_128=(name == "dyn_sts128"))
            return
        if name in ("sts32", "sts64", "sts128"):
            if args[0][0] != "ident" or args[0][1] not in self.smem: raise self._err("E_UNDEF", f"undefined shared array {args[0]}")
            base_off, _, elem_bytes, _ = self.smem[args[0][1]]
            self._emit_smem_store(base_off, elem_bytes, args[1], args[2], pred=pred, is_128=(name == "sts128"), is_64=(name == "sts64"))
            return
        ur = self.ur_desc
        if name in ("stg256", "stg256_sys"):
            ptr, val = self.eval_expr(args[0]), self.eval_expr(args[1])
            addr_reads = (ptr.regs[0], ptr.regs[1])
            self.recent_mem_addr = set(addr_reads)
            ss = name == "stg256_sys"
            self.emit(Op(lambda wr, rd, wait, stall, pa=ptr.regs[0], vlo=val.regs[0], vhi=val.regs[4], u=ur, p=pred, s=ss: isa.encode_stg256(pa, vlo, vhi, u, strong_sys=s, pred=p, neg=False, rd=rd, stall=stall, wait=wait), reads=addr_reads + val.regs, preads=(pred,), mem_addr_reads=addr_reads + val.regs, ureads=(ur, ur + 1), is_store=True))
            return
        ptr, off = self.eval_addr_offset(args[0])
        wbits, cbits = STG_SPEC[name]
        val = self.eval_expr(args[1])
        if wbits == isa.STG_W_64 and len(val.regs) == 1: val = self._as_u64(val)
        addr_reads = (ptr.regs[0], ptr.regs[1])
        self.recent_mem_addr = set(addr_reads)
        self.emit(Op(lambda wr, rd, wait, stall, pa=ptr.regs[0], rv=val.regs[0], u=ur, wb=wbits, cb=cbits, o=off, p=pred: isa.encode_stg(pa, rv, u, width_bits=wb, cache=cb, offset=o, pred=p, neg=False, rd=rd, stall=stall, wait=wait), reads=addr_reads + val.regs, preads=(pred,), mem_addr_reads=addr_reads + val.regs, ureads=(ur, ur + 1), is_store=True))

    def can_pipeline_loop(self, var, cond, step, body):
        if cond[0] != "bin" or cond[1] != "<" or cond[2] != ("ident", var): return False
        if step[0] != "assign" or step[1] != "+=" or step[2] != ("ident", var): return False
        loads = 0
        for st in body:
            if st[0] == "decl" and st[4] is not None and st[4][0] == "call" and st[4][1] in LOAD_CALLS: loads += 1
            else: break
        return 1 <= loads < len(body)

    def compile_for(self, st, pipelined=False):
        _, _, vtype, var, init_e, cond_e, step_st, body = st
        if pipelined:
            if not self.can_pipeline_loop(var, cond_e, step_st, body):
                raise self._err("E_PIPELINE_SHAPE", f"pipeline for ({var}) requires cond '{var} < N', step '{var} += S', and >=1 leading load decl followed by compute")
            self.compile_pipelined_for(vtype, var, init_e, cond_e, step_st, body)
            return
        self.push_scope()
        ivar = self.alloc_val(vtype, temp=False)
        self.bind_var(var, ivar)
        self.push_temps()
        self.eval_into(init_e, ivar)
        self.pop_temps(keep=ivar)
        lbl_head, lbl_end = self.new_label("LOOP"), self.new_label("ENDLOOP")
        conv_bar, lbl_reconv = self._begin_bssy()
        self.emit_branch_cond(cond_e, lbl_end, False)
        self.emit_label(lbl_head)
        pre_unset = self._snapshot_unset()
        self.loop_end_stack.append(lbl_end)
        self.push_scope()
        self.compile_scoped_stmts(body)
        self.pop_scope()
        self.loop_end_stack.pop()
        self._restore_unset(pre_unset)
        self.push_temps()
        self.compile_stmt(step_st)
        self.pop_temps()
        self.emit_branch_cond(cond_e, lbl_head, True)
        self._end_bssy(lbl_end, conv_bar, lbl_reconv)
        self.pop_scope()

    def compile_while(self, cond_e, body):
        lbl_head, lbl_end = self.new_label("WLOOP"), self.new_label("WEND")
        conv_bar, lbl_reconv = self._begin_bssy()
        cv = try_eval_const(cond_e, self.consts)
        if cv is None:
            self.emit_branch_cond(cond_e, lbl_end, False)
        elif not cv:
            self._end_bssy(lbl_end, conv_bar, lbl_reconv)
            return
        self.emit_label(lbl_head)
        pre_unset = self._snapshot_unset()
        self.loop_end_stack.append(lbl_end)
        self.push_scope()
        self.compile_scoped_stmts(body)
        self.pop_scope()
        self.loop_end_stack.pop()
        self._restore_unset(pre_unset)
        if cv is not None:
            self.emit(Op(lambda delta, wr, rd, wait, stall: isa.encode_bra(delta, stall=stall, wait=wait), is_branch=True, target_label=lbl_head))
        else:
            self.emit_branch_cond(cond_e, lbl_head, True)
        self._end_bssy(lbl_end, conv_bar, lbl_reconv)

    def compile_pipelined_for(self, vtype, var, init_e, cond_e, step_st, body):
        load_stmts = []
        for st in body:
            if st[0] == "decl" and st[4] is not None and st[4][0] == "call" and st[4][1] in LOAD_CALLS: load_stmts.append(st)
            else: break
        comp_stmts = body[len(load_stmts):]
        self.push_scope()
        ivar, inext = self.alloc_val(vtype, temp=False), self.alloc_val(vtype, temp=False)
        self.bind_var(var, ivar)
        self.push_temps()
        self.eval_into(init_e, ivar)
        self.pop_temps(keep=ivar)
        limit_expr, step_expr = cond_e[3], step_st[3]
        bank0, bank1 = {}, {}
        for lst in load_stmts:
            ltype, lname = lst[2], lst[3]
            bank0[lname] = self.alloc_val(ltype, temp=False)
            bank1[lname] = self.alloc_val(ltype, temp=False)
        lbl_loop, lbl_epi0, lbl_epi1, lbl_end = self.new_label("PLOOP"), self.new_label("PEPI0"), self.new_label("PEPI1"), self.new_label("PEND")
        conv_bar, lbl_reconv = self._begin_bssy()
        self.push_temps()
        p_init = self.eval_cond(("bin", "<", ("ident", var), limit_expr), pred=0)
        self.emit(Op(lambda delta, wr, rd, wait, stall, p=p_init: isa.encode_bra(delta, pred=p, neg=True, stall=stall, wait=wait), preads=(p_init,), is_branch=True, target_label=lbl_end))
        self.pop_temps()

        def emit_bank_loads(idx_val, bank, bar_id):
            self.batch_counter += 1
            bid, saved = self.batch_counter, self.scopes[-1][var]
            self.scopes[-1][var] = idx_val
            self.push_temps()
            for lst in load_stmts:
                lname, lexpr = lst[3], lst[4]
                if len(lst) == 6 and isinstance(lst[-1], int): self.cur_line = lst[-1]
                self._check_arity(lexpr[1], lexpr[2])
                self.emit_load_call(lexpr[1], lexpr[2], bank[lname], forced_wr=bar_id, batch_id=bid)
            self.pop_temps()
            self.scopes[-1][var] = saved

        def emit_bank_compute(bank, bar_id):
            pre_unset = self._snapshot_unset()
            self.push_scope()
            self.scopes[-1].update(bank)
            self.push_scope()
            start_idx = len(self.ops)
            self.loop_end_stack.append("__PIPELINE__")
            try: self.compile_stmts(comp_stmts)
            finally: self.loop_end_stack.pop()
            bank_regs = {r for lval in bank.values() for r in lval.regs}
            for op in self.ops[start_idx:]:
                if op.label is None and (op.reads & bank_regs):
                    op.forced_wait |= 1 << bar_id
                    break
            self.pop_scope()
            self.scopes.pop()
            self._restore_unset(pre_unset)

        def emit_step(dst_v, src_v):
            self.push_temps()
            s_const = try_eval_const(step_expr, self.consts)
            if s_const is not None:
                self.emit(Op(lambda wr, rd, wait, stall, d=dst_v.r0, a=src_v.r0, im=int(s_const): isa.encode_iadd3_i(d, a, im, stall=stall, wait=wait), reads=(src_v.r0,), writes=(dst_v.r0,)))
            else:
                sv = self.eval_expr(step_expr)
                self.emit(Op(lambda wr, rd, wait, stall, d=dst_v.r0, a=src_v.r0, b=sv.r0: isa.encode_iadd3_r(d, a, b, stall=stall, wait=wait), reads=(src_v.r0, sv.r0), writes=(dst_v.r0,)))
            self.pop_temps()

        emit_bank_loads(ivar, bank0, bar_id=4)
        emit_step(inext, ivar)
        self.emit_label(lbl_loop)
        for cur_bank, nxt_bank, cur_bar, nxt_bar, epi_lbl in ((bank0, bank1, 4, 5, lbl_epi0), (bank1, bank0, 5, 4, lbl_epi1)):
            self.push_temps()
            p_chk = self.eval_cmp_val(inext, limit_expr, "<", pred=0)
            self.emit(Op(lambda delta, wr, rd, wait, stall, p=p_chk: isa.encode_bra(delta, pred=p, neg=True, stall=stall, wait=wait), preads=(p_chk,), is_branch=True, target_label=epi_lbl))
            self.pop_temps()
            emit_bank_loads(inext, nxt_bank, bar_id=nxt_bar)
            emit_bank_compute(cur_bank, bar_id=cur_bar)
            self.emit(Op(lambda wr, rd, wait, stall, d=ivar.r0, s=inext.r0: isa.encode_mov_r(d, s, stall=stall, wait=wait), reads=(inext.r0,), writes=(ivar.r0,)))
            emit_step(inext, ivar)
        self.emit(Op(lambda delta, wr, rd, wait, stall: isa.encode_bra(delta, stall=stall, wait=wait), is_branch=True, target_label=lbl_loop))
        self.emit_label(lbl_epi0)
        emit_bank_compute(bank0, bar_id=4)
        self.emit(Op(lambda delta, wr, rd, wait, stall: isa.encode_bra(delta, stall=stall, wait=wait), is_branch=True, target_label=lbl_end))
        self.emit_label(lbl_epi1)
        emit_bank_compute(bank1, bar_id=5)
        self._end_bssy(lbl_end, conv_bar, lbl_reconv)
        for v in (*bank0.values(), *bank1.values(), inext): self.alloc.free(v.regs)
        self.pop_scope()

    def compile_assign(self, op, lhs, rhs):
        dst = self.eval_lvalue(lhs)
        self.eval_into(rhs if op == "=" else ("bin", op[0], lhs, rhs), dst)
        if lhs[0] == "ident":
            self.lookup_var(lhs[1]).unset_mask = 0
        elif lhs[0] in ("index", "field") and lhs[1][0] == "ident":
            base = self.lookup_var(lhs[1][1])
            idx = self._vec_idx(base, lhs[0], lhs[2])
            base.unset_mask &= ~(1 << idx)
        else:
            root = lhs
            while root[0] != "ident": root = root[1]
            self.lookup_var(root[1]).unset_mask = 0

    def _vec_idx(self, base, kind, key):
        if kind == "field":
            if key not in FIELD_IDX: raise self._err("E_VEC_INDEX", f"invalid vector field .{key} on {base.vtype}")
            idx = FIELD_IDX[key]
        else:
            idx = self._const_int(key, "vector index")
        if idx < 0 or idx >= len(base.regs):
            raise self._err("E_VEC_INDEX", f"vector index {idx} out of range for {base.vtype} (len {len(base.regs)})")
        return idx

    def _emit_pack(self, vtype, src_regs, hint_dst):
        d = self.dst_for(vtype, hint_dst)
        if any(dr in src_regs[i + 1:] for i, dr in enumerate(d.regs)):
            d = self.alloc_val(vtype, temp=True)
        for dr, sr in zip(d.regs, src_regs):
            if dr != sr:
                self.emit(Op(lambda wr, rd, wait, stall, r=dr, s=sr: isa.encode_mov_r(r, s, stall=stall, wait=wait), reads=(sr,), writes=(dr,)))
        return d

    def _check_undef(self, name):
        if "__" in name:
            base, idx = name.rsplit("__", 1)
            if base in self.reg_arrays:
                raise self._err("E_VEC_INDEX", f"register array {base} index {idx} out of range 0..{self.reg_arrays[base] - 1}")
        raise self._err("E_UNDEF", f"undefined identifier {name!r}")

    def eval_lvalue(self, expr):
        if expr[0] == "ident":
            v = self.lookup_var(expr[1])
            if v is not None: return v
            if expr[1] in self.param_offsets: raise self._err("E_ASSIGN_PARAM", f"cannot assign to kernel parameter {expr[1]!r}")
            self._check_undef(expr[1])
        if expr[0] in ("index", "field"):
            base = self.eval_lvalue(expr[1])
            idx = self._vec_idx(base, expr[0], expr[2])
            return Val("f32" if base.vtype.startswith("f32") else "u32", (base.regs[idx],))
        raise self._err("E_SYNTAX", f"invalid lvalue: {expr}")

    def _as_u64(self, v):
        if v.vtype == "u64" or len(v.regs) == 2: return v
        d = self.alloc_val("u64", temp=True)
        self.emit(Op(lambda wr, rd, wait, stall, r=d.regs[0], s=v.r0: isa.encode_mov_r(r, s, stall=stall, wait=wait), reads=(v.r0,), writes=(d.regs[0],)))
        self.emit(Op(lambda wr, rd, wait, stall, r=d.regs[1]: isa.encode_mov_i(r, 0, stall=stall, wait=wait), writes=(d.regs[1],)))
        return d

    def _const_u64(self, val):
        d = self.alloc_val("u64", temp=True)
        self.emit(Op(lambda wr, rd, wait, stall, r=d.regs[0], im=int(val) & 0xFFFFFFFF: isa.encode_mov_i(r, im, stall=stall, wait=wait), writes=(d.regs[0],)))
        self.emit(Op(lambda wr, rd, wait, stall, r=d.regs[1], im=(int(val) >> 32) & 0xFFFFFFFF: isa.encode_mov_i(r, im, stall=stall, wait=wait), writes=(d.regs[1],)))
        return d

    def _emit_cmp_u64(self, lv64, rhs_expr, rc, op_str, pred, rhs_v=None):
        cmp_op = CMP_MAP[op_str]
        alo, ahi = lv64.regs[0], lv64.regs[1]
        if op_str in ("==", "!="):
            t = self.alloc_val("u32", temp=True)
            if rc is not None:
                blo, bhi = int(rc) & 0xFFFFFFFF, (int(rc) >> 32) & 0xFFFFFFFF
                if blo == 0 and bhi == 0:
                    self.emit(Op(lambda wr, rd, wait, stall, r=t.r0, a=alo, b=ahi: isa.encode_lop3_r(r, a, b, lut=0xFC, stall=stall, wait=wait), reads=(alo, ahi), writes=(t.r0,)))
                else:
                    t0, t1 = self.alloc_val("u32", temp=True), self.alloc_val("u32", temp=True)
                    if blo == 0:
                        self.emit(Op(lambda wr, rd, wait, stall, r=t0.r0, s=alo: isa.encode_mov_r(r, s, stall=stall, wait=wait), reads=(alo,), writes=(t0.r0,)))
                    else:
                        self.emit(Op(lambda wr, rd, wait, stall, r=t0.r0, a=alo, im=blo: isa.encode_lop3_i(r, a, im, lut=0x3C, stall=stall, wait=wait), reads=(alo,), writes=(t0.r0,)))
                    if bhi == 0:
                        self.emit(Op(lambda wr, rd, wait, stall, r=t1.r0, s=ahi: isa.encode_mov_r(r, s, stall=stall, wait=wait), reads=(ahi,), writes=(t1.r0,)))
                    else:
                        self.emit(Op(lambda wr, rd, wait, stall, r=t1.r0, a=ahi, im=bhi: isa.encode_lop3_i(r, a, im, lut=0x3C, stall=stall, wait=wait), reads=(ahi,), writes=(t1.r0,)))
                    self.emit(Op(lambda wr, rd, wait, stall, r=t.r0, a=t0.r0, b=t1.r0: isa.encode_lop3_r(r, a, b, lut=0xFC, stall=stall, wait=wait), reads=(t0.r0, t1.r0), writes=(t.r0,)))
            else:
                rv64 = self._as_u64(rhs_v if rhs_v is not None else self.eval_expr(rhs_expr))
                t0, t1 = self.alloc_val("u32", temp=True), self.alloc_val("u32", temp=True)
                self.emit(Op(lambda wr, rd, wait, stall, r=t0.r0, a=alo, b=rv64.regs[0]: isa.encode_lop3_r(r, a, b, lut=0x3C, stall=stall, wait=wait), reads=(alo, rv64.regs[0]), writes=(t0.r0,)))
                self.emit(Op(lambda wr, rd, wait, stall, r=t1.r0, a=ahi, b=rv64.regs[1]: isa.encode_lop3_r(r, a, b, lut=0x3C, stall=stall, wait=wait), reads=(ahi, rv64.regs[1]), writes=(t1.r0,)))
                self.emit(Op(lambda wr, rd, wait, stall, r=t.r0, a=t0.r0, b=t1.r0: isa.encode_lop3_r(r, a, b, lut=0xFC, stall=stall, wait=wait), reads=(t0.r0, t1.r0), writes=(t.r0,)))
            self.emit(Op(lambda wr, rd, wait, stall, p=pred, a=t.r0, c=cmp_op: isa.encode_isetp_i(p, a, 0, cmp_op=c, unsigned=True, stall=stall, wait=wait), reads=(t.r0,), pwrites=(pred,), fixed_lat=13))
            return pred
        strict_op = isa.CMP_LT if op_str in ("<", "<=") else isa.CMP_GT
        one, r_lo, r_eq, r_st = (self.alloc_val("u32", temp=True) for _ in range(4))
        self.emit(Op(lambda wr, rd, wait, stall, r=one.r0: isa.encode_mov_i(r, 1, stall=stall, wait=wait), writes=(one.r0,)))
        if rc is not None:
            blo, bhi = int(rc) & 0xFFFFFFFF, (int(rc) >> 32) & 0xFFFFFFFF
            self.emit(Op(lambda wr, rd, wait, stall, p=pred, a=alo, im=blo, c=cmp_op: isa.encode_isetp_i(p, a, im, cmp_op=c, unsigned=True, stall=stall, wait=wait), reads=(alo,), pwrites=(pred,), fixed_lat=13))
            self.emit(Op(lambda wr, rd, wait, stall, r=r_lo.r0, a=one.r0, p=pred: isa.encode_sel_i(r, a, 0, p, stall=stall, wait=wait), reads=(one.r0,), preads=(pred,), writes=(r_lo.r0,)))
            self.emit(Op(lambda wr, rd, wait, stall, p=pred, a=ahi, im=bhi: isa.encode_isetp_i(p, a, im, cmp_op=isa.CMP_EQ, unsigned=True, stall=stall, wait=wait), reads=(ahi,), pwrites=(pred,), fixed_lat=13))
            self.emit(Op(lambda wr, rd, wait, stall, r=r_eq.r0, a=one.r0, p=pred: isa.encode_sel_i(r, a, 0, p, stall=stall, wait=wait), reads=(one.r0,), preads=(pred,), writes=(r_eq.r0,)))
            self.emit(Op(lambda wr, rd, wait, stall, p=pred, a=ahi, im=bhi, c=strict_op: isa.encode_isetp_i(p, a, im, cmp_op=c, unsigned=True, stall=stall, wait=wait), reads=(ahi,), pwrites=(pred,), fixed_lat=13))
            self.emit(Op(lambda wr, rd, wait, stall, r=r_st.r0, a=one.r0, p=pred: isa.encode_sel_i(r, a, 0, p, stall=stall, wait=wait), reads=(one.r0,), preads=(pred,), writes=(r_st.r0,)))
        else:
            rv64 = self._as_u64(rhs_v if rhs_v is not None else self.eval_expr(rhs_expr))
            blo, bhi = rv64.regs[0], rv64.regs[1]
            self.emit(Op(lambda wr, rd, wait, stall, p=pred, a=alo, b=blo, c=cmp_op: isa.encode_isetp_r(p, a, b, cmp_op=c, unsigned=True, stall=stall, wait=wait), reads=(alo, blo), pwrites=(pred,), fixed_lat=13))
            self.emit(Op(lambda wr, rd, wait, stall, r=r_lo.r0, a=one.r0, p=pred: isa.encode_sel_i(r, a, 0, p, stall=stall, wait=wait), reads=(one.r0,), preads=(pred,), writes=(r_lo.r0,)))
            self.emit(Op(lambda wr, rd, wait, stall, p=pred, a=ahi, b=bhi: isa.encode_isetp_r(p, a, b, cmp_op=isa.CMP_EQ, unsigned=True, stall=stall, wait=wait), reads=(ahi, bhi), pwrites=(pred,), fixed_lat=13))
            self.emit(Op(lambda wr, rd, wait, stall, r=r_eq.r0, a=one.r0, p=pred: isa.encode_sel_i(r, a, 0, p, stall=stall, wait=wait), reads=(one.r0,), preads=(pred,), writes=(r_eq.r0,)))
            self.emit(Op(lambda wr, rd, wait, stall, p=pred, a=ahi, b=bhi, c=strict_op: isa.encode_isetp_r(p, a, b, cmp_op=c, unsigned=True, stall=stall, wait=wait), reads=(ahi, bhi), pwrites=(pred,), fixed_lat=13))
            self.emit(Op(lambda wr, rd, wait, stall, r=r_st.r0, a=one.r0, p=pred: isa.encode_sel_i(r, a, 0, p, stall=stall, wait=wait), reads=(one.r0,), preads=(pred,), writes=(r_st.r0,)))
        self.emit(Op(lambda wr, rd, wait, stall, r=r_st.r0, a=r_st.r0, b=r_eq.r0, c=r_lo.r0: isa.encode_lop3_r(r, a, b, rc=c, lut=0xF8, stall=stall, wait=wait), reads=(r_st.r0, r_eq.r0, r_lo.r0), writes=(r_st.r0,)))
        self.emit(Op(lambda wr, rd, wait, stall, p=pred, a=r_st.r0: isa.encode_isetp_i(p, a, 0, cmp_op=isa.CMP_NE, unsigned=True, stall=stall, wait=wait), reads=(r_st.r0,), pwrites=(pred,), fixed_lat=13))
        return pred

    def eval_cmp_val(self, lhs_v, rhs_expr, op_str, pred=0):
        cmp_op, is_float, is_signed = CMP_MAP[op_str], lhs_v.vtype == "f32", lhs_v.vtype == "i32"
        rc = try_eval_const(rhs_expr, self.consts)
        if rc is not None:
            if is_float and not isinstance(rc, float):
                raise self._err("E_TYPE", f"cannot compare f32 with integer constant {rc} using {op_str!r}")
            if not is_float and isinstance(rc, float):
                raise self._err("E_TYPE", f"cannot compare {lhs_v.vtype} with float constant {rc} using {op_str!r}")
        rc64 = isinstance(rc, int) and (rc > 0xFFFFFFFF or rc < -0x80000000)
        if lhs_v.vtype == "u64" or rc64:
            return self._emit_cmp_u64(self._as_u64(lhs_v), rhs_expr, rc, op_str, pred)
        if rc is not None:
            if is_float:
                self.emit(Op(lambda wr, rd, wait, stall, p=pred, a=lhs_v.r0, f=float(rc), c=cmp_op: isa.encode_fsetp_i(p, a, f, cmp_op=c, stall=stall, wait=wait), reads=(lhs_v.r0,), pwrites=(pred,), fixed_lat=13))
            else:
                self.emit(Op(lambda wr, rd, wait, stall, p=pred, a=lhs_v.r0, im=int(rc) & 0xFFFFFFFF, c=cmp_op, u=not is_signed: isa.encode_isetp_i(p, a, im, cmp_op=c, unsigned=u, stall=stall, wait=wait), reads=(lhs_v.r0,), pwrites=(pred,), fixed_lat=13))
            return pred
        rhs_v = self.eval_expr(rhs_expr)
        if is_float != (rhs_v.vtype == "f32"):
            raise self._err("E_TYPE", f"cannot compare {lhs_v.vtype} and {rhs_v.vtype} using {op_str!r}")
        if rhs_v.vtype == "u64":
            return self._emit_cmp_u64(self._as_u64(lhs_v), rhs_expr, None, op_str, pred, rhs_v=rhs_v)
        if is_float:
            self.emit(Op(lambda wr, rd, wait, stall, p=pred, a=lhs_v.r0, b=rhs_v.r0, c=cmp_op: isa.encode_fsetp_r(p, a, b, cmp_op=c, stall=stall, wait=wait), reads=(lhs_v.r0, rhs_v.r0), pwrites=(pred,), fixed_lat=13))
        else:
            sgn = is_signed or rhs_v.vtype == "i32"
            self.emit(Op(lambda wr, rd, wait, stall, p=pred, a=lhs_v.r0, b=rhs_v.r0, c=cmp_op, u=not sgn: isa.encode_isetp_r(p, a, b, cmp_op=c, unsigned=u, stall=stall, wait=wait), reads=(lhs_v.r0, rhs_v.r0), pwrites=(pred,), fixed_lat=13))
        return pred

    def eval_cond(self, expr, pred=0):
        if expr[0] == "bin" and expr[1] in CMP_MAP:
            return self.eval_cmp_val(self.eval_expr(expr[2]), expr[3], expr[1], pred=pred)
        v = self.eval_expr(expr)
        if v.vtype == "u64":
            tmp = self.alloc_val("u32", temp=True)
            self.emit(Op(lambda wr, rd, wait, stall, r=tmp.r0, a=v.regs[0], b=v.regs[1]: isa.encode_lop3_r(r, a, b, lut=0xFC, stall=stall, wait=wait), reads=v.regs, writes=(tmp.r0,)))
            self.emit(Op(lambda wr, rd, wait, stall, p=pred, a=tmp.r0: isa.encode_isetp_i(p, a, 0, cmp_op=isa.CMP_NE, unsigned=True, stall=stall, wait=wait), reads=(tmp.r0,), pwrites=(pred,), fixed_lat=13))
            return pred
        self.emit(Op(lambda wr, rd, wait, stall, p=pred, a=v.r0: isa.encode_isetp_i(p, a, 0, cmp_op=isa.CMP_NE, unsigned=True, stall=stall, wait=wait), reads=(v.r0,), pwrites=(pred,), fixed_lat=13))
        return pred

    def eval_into(self, expr, dst):
        if expr[0] == "call" and expr[1] in LOAD_CALLS:
            self._check_arity(expr[1], expr[2])
            self.emit_load_call(expr[1], expr[2], dst)
            return dst
        if expr[0] == "call" and expr[1] == "fma":
            self._check_arity("fma", expr[2])
            a = self.eval_expr(expr[2][0])
            b_const, c_const = try_eval_const(expr[2][1], self.consts), try_eval_const(expr[2][2], self.consts)
            if c_const is not None and float(c_const) == 0.0:
                if b_const is not None:
                    self.emit(Op(lambda wr, rd, wait, stall, d=dst.r0, ra=a.r0, f=float(b_const): isa.encode_fmul_i(d, ra, f, stall=stall, wait=wait), reads=(a.r0,), writes=(dst.r0,), pipe="fp32"))
                else:
                    b = self.eval_expr(expr[2][1])
                    self.emit(Op(lambda wr, rd, wait, stall, d=dst.r0, ra=a.r0, rb=b.r0: isa.encode_fmul_r(d, ra, rb, stall=stall, wait=wait), reads=(a.r0, b.r0), writes=(dst.r0,), pipe="fp32"))
                return dst
            c = self.eval_expr(expr[2][2])
            if b_const is not None:
                self.emit(Op(lambda wr, rd, wait, stall, d=dst.r0, ra=a.r0, f=float(b_const), rc=c.r0: isa.encode_ffma_i(d, ra, f, rc, stall=stall, wait=wait), reads=(a.r0, c.r0), writes=(dst.r0,), pipe="fp32"))
            else:
                b = self.eval_expr(expr[2][1])
                self.emit(Op(lambda wr, rd, wait, stall, d=dst.r0, ra=a.r0, rb=b.r0, rc=c.r0: isa.encode_ffma_r(d, ra, rb, rc, stall=stall, wait=wait), reads=(a.r0, b.r0, c.r0), writes=(dst.r0,), pipe="fp32"))
            return dst
        cval = try_eval_const(expr, self.consts)
        if cval is not None:
            if dst.vtype == "f32" and not isinstance(cval, float):
                raise self._err("E_TYPE", f"cannot assign integer literal {cval} to f32 (use {cval}.0f)")
            if dst.vtype != "f32" and isinstance(cval, float):
                raise self._err("E_TYPE", f"cannot assign float literal {cval} to {dst.vtype}")
        val = self.eval_expr(expr, hint_dst=dst)
        widened = dst.vtype == "u64" and len(val.regs) == 1 and val.vtype != "f32"
        if (len(val.regs) != len(dst.regs) and not widened) or (len(dst.regs) == len(val.regs) == 1 and (dst.vtype == "f32") != (val.vtype == "f32")):
            raise self._err("E_TYPE", f"cannot assign {val.vtype} value to {dst.vtype}")
        if val.regs != dst.regs:
            for d_r, s_r in zip(dst.regs, val.regs):
                self.emit(Op(lambda wr, rd, wait, stall, d=d_r, s=s_r: isa.encode_mov_r(d, s, stall=stall, wait=wait), reads=(s_r,), writes=(d_r,)))
            if len(dst.regs) == 2 and len(val.regs) == 1:
                self.emit(Op(lambda wr, rd, wait, stall, d=dst.regs[1]: isa.encode_mov_i(d, 0, stall=stall, wait=wait), writes=(dst.regs[1],)))
        return dst

    def eval_addr_offset(self, expr):
        if expr[0] == "call" and expr[1] == "ptr_add":
            self._check_arity("ptr_add", expr[2])
            a = expr[2]
            idx_c, str_c = try_eval_const(a[1], self.consts), try_eval_const(a[2], self.consts)
            if idx_c is not None and str_c is not None:
                byte_off = int(idx_c) * int(str_c)
                if -0x800000 <= byte_off < 0x800000:
                    return self.eval_expr(a[0]), byte_off
        return self.eval_expr(expr), 0

    def emit_load_call(self, fn_name, args, dst, forced_wr=None, batch_id=None):
        _, mode = LOAD_CALLS[fn_name]
        ur = self.ur_desc
        if mode.startswith("256_"):
            ptr = self.eval_expr(args[0])
            addr_reads = (ptr.regs[0], ptr.regs[1])
            self.recent_mem_addr = set(addr_reads)
            pol = {"256_ef": "ef", "256_el": "el", "256_def": "default", "256_sys": "strong_sys"}[mode]
            self.emit(Op(lambda wr, rd, wait, stall, rlo=dst.regs[0], rhi=dst.regs[4], pa=ptr.regs[0], u=ur, p=pol: isa.encode_ldg256(rlo, rhi, pa, u, policy=p, wr=wr, rd_bar=rd, stall=stall, wait=wait), reads=addr_reads, mem_addr_reads=addr_reads, ureads=(ur, ur + 1), writes=dst.regs, var_lat=True, forced_wr=forced_wr, batch_id=batch_id))
            return
        ptr, off = self.eval_addr_offset(args[0])
        addr_reads = (ptr.regs[0], ptr.regs[1])
        self.recent_mem_addr = set(addr_reads)
        wbits, cbits = LDG_SPEC[mode]
        self.emit(Op(lambda wr, rd, wait, stall, r=dst.regs[0], pa=ptr.regs[0], u=ur, wb=wbits, cb=cbits, o=off: isa.encode_ldg(r, pa, u, width_bits=wb, cache=cb, offset=o, wr=wr, rd_bar=rd, stall=stall, wait=wait), reads=addr_reads, mem_addr_reads=addr_reads, ureads=(ur, ur + 1), writes=dst.regs, var_lat=True, forced_wr=forced_wr, batch_id=batch_id))
        if "_acq_" in mode:
            self.emit(Op(lambda wr, rd, wait, stall: isa.encode_cctl_ivall(stall=max(stall, 6), wait=wait), is_bar=True))

    def eval_expr(self, expr, hint_dst=None):
        cval = try_eval_const(expr, self.consts)
        if cval is not None:
            if isinstance(cval, float):
                d = self.dst_for("f32", hint_dst)
                self.emit(Op(lambda wr, rd, wait, stall, r=d.r0, im=isa.f32_bits(cval): isa.encode_mov_i(r, im, stall=stall, wait=wait), writes=(d.r0,)))
                return d
            iv = int(cval)
            need64 = (hint_dst is not None and hint_dst.vtype == "u64") or iv > 0xFFFFFFFF or iv < -0x80000000
            d = self.dst_for("u64", hint_dst) if need64 else self.dst_for("u32", hint_dst, non_f32=True)
            self.emit(Op(lambda wr, rd, wait, stall, r=d.r0, im=iv & 0xFFFFFFFF: isa.encode_mov_i(r, im, stall=stall, wait=wait), writes=(d.r0,)))
            if len(d.regs) == 2:
                self.emit(Op(lambda wr, rd, wait, stall, r=d.regs[1], im=(iv >> 32) & 0xFFFFFFFF: isa.encode_mov_i(r, im, stall=stall, wait=wait), writes=(d.regs[1],)))
            return d
        kind = expr[0]
        if kind == "ident":
            v = self.lookup_var(expr[1])
            if v is not None and v.unset_mask: raise self._err("E_UNINIT", "register '%s' is read before it is assigned" % re.sub(r"^__m\d+_", "", re.sub(r"__(\d+)$", r"[\1]", expr[1])))
            if v is not None: return v
            if expr[1] in self.param_offsets: return self.get_param(expr[1])
            self._check_undef(expr[1])
        if kind in ("index", "field"):
            if expr[1][0] == "ident":
                base = self.lookup_var(expr[1][1])
                if base is not None:
                    idx = self._vec_idx(base, kind, expr[2])
                    if base.unset_mask & (1 << idx):
                        raise self._err("E_UNINIT", "register '%s' lane %d is read before it is assigned" % (re.sub(r"^__m\d+_", "", re.sub(r"__(\d+)$", r"[\1]", expr[1][1])), idx))
                    return Val("f32" if base.vtype.startswith("f32") else "u32", (base.regs[idx],))
            base = self.eval_expr(expr[1])
            idx = self._vec_idx(base, kind, expr[2])
            return Val("f32" if base.vtype.startswith("f32") else "u32", (base.regs[idx],))
        if kind == "ternary":
            _, cond, t_e, f_e = expr
            cv = try_eval_const(cond, self.consts)
            if cv is not None: return self.eval_expr(t_e if cv else f_e, hint_dst=hint_dst)
            tv, fc = self.eval_expr(t_e), try_eval_const(f_e, self.consts)
            if fc is not None:
                if tv.vtype == "f32" and not isinstance(fc, float): raise self._err("E_TYPE", f"ternary mixes f32 and integer constant {fc}")
                if tv.vtype != "f32" and isinstance(fc, float): raise self._err("E_TYPE", f"ternary mixes {tv.vtype} and float constant {fc}")
            fc64 = isinstance(fc, int) and (fc > 0xFFFFFFFF or fc < -0x80000000)
            if fc is not None and tv.vtype != "u64" and not fc64 and len(tv.regs) == 1:
                d = self.dst_for(tv.vtype, hint_dst)
                pred, imm = self.eval_cond(cond, pred=1), (isa.f32_bits(fc) if tv.vtype == "f32" else (int(fc) & 0xFFFFFFFF))
                self.emit(Op(lambda wr, rd, wait, stall, r=d.r0, a=tv.r0, im=imm, p=pred: isa.encode_sel_i(r, a, im, p, stall=stall, wait=wait), reads=(tv.r0,), preads=(pred,), writes=(d.r0,)))
                return d
            fv = self._const_u64(int(fc)) if (fc is not None and (tv.vtype == "u64" or fc64)) else self.eval_expr(f_e)
            if (tv.vtype == "f32") != (fv.vtype == "f32"): raise self._err("E_TYPE", f"ternary branches mix {tv.vtype} and {fv.vtype}")
            if tv.vtype == "u64" or fv.vtype == "u64":
                tv, fv = self._as_u64(tv), self._as_u64(fv)
                d = self.dst_for("u64", hint_dst)
            else:
                d = self.dst_for("i32" if (tv.vtype == "i32" or fv.vtype == "i32") else tv.vtype, hint_dst)
            pred = self.eval_cond(cond, pred=1)
            for dr, tr, fr in zip(d.regs, tv.regs, fv.regs):
                self.emit(Op(lambda wr, rd, wait, stall, r=dr, a=tr, b=fr, p=pred: isa.encode_sel_r(r, a, b, p, stall=stall, wait=wait), reads=(tr, fr), preads=(pred,), writes=(dr,)))
            return d
        if kind == "un":
            op, v = expr[1], self.eval_expr(expr[2])
            d = self.dst_for(v.vtype, hint_dst)
            if op == "-":
                if v.vtype == "f32":
                    self.emit(Op(lambda wr, rd, wait, stall, r=d.r0, a=v.r0: isa.encode_lop3_i(r, a, 0x80000000, lut=0x3C, stall=stall, wait=wait), reads=(v.r0,), writes=(d.r0,)))
                elif v.vtype == "u64":
                    self.emit(Op(lambda wr, rd, wait, stall, r=d.r0, b=v.r0: isa.encode_iadd64(r, isa.RZ, b, neg_b=True, stall=stall, wait=wait), reads=v.regs, writes=d.regs, fixed_lat=8, pipe="int64"))
                else:
                    self.emit(Op(lambda wr, rd, wait, stall, r=d.r0, b=v.r0: isa.encode_iadd3_r(r, isa.RZ, b, neg_b=True, stall=stall, wait=wait), reads=(v.r0,), writes=(d.r0,)))
            elif op == "~":
                if v.vtype == "f32": raise self._err("E_TYPE", "bitwise '~' cannot be applied to f32")
                for dr, vr in zip(d.regs, v.regs):
                    self.emit(Op(lambda wr, rd, wait, stall, r=dr, a=vr: isa.encode_lop3_i(r, a, 0, lut=0x0F, stall=stall, wait=wait), reads=(vr,), writes=(dr,)))
            else:
                raise self._err("E_UNSUPPORTED_OP", f"unsupported runtime unary op {op!r}")
            return d
        if kind == "bin": return self.eval_bin(expr[1], expr[2], expr[3], hint_dst=hint_dst)
        if kind == "call": return self.eval_call(expr[1], expr[2], hint_dst=hint_dst)
        raise self._err("E_UNSUPPORTED_OP", f"unsupported expr kind {kind!r}")

    def _emit_u64_shl_const(self, lhs, sh, dst=None):
        if sh == 0: return lhs
        d = self.alloc_val("u64", temp=True) if dst is None else dst
        if sh >= 32:
            if sh == 32: self.emit(Op(lambda wr, rd, wait, stall, r=d.regs[1], s=lhs.regs[0]: isa.encode_mov_r(r, s, stall=stall, wait=wait), reads=(lhs.regs[0],), writes=(d.regs[1],)))
            else: self.emit(Op(lambda wr, rd, wait, stall, r=d.regs[1], a=lhs.regs[0], s=sh - 32: isa.encode_shf_l_i(r, a, s, stall=stall, wait=wait), reads=(lhs.regs[0],), writes=(d.regs[1],)))
            self.emit(Op(lambda wr, rd, wait, stall, r=d.regs[0]: isa.encode_mov_i(r, 0, stall=stall, wait=wait), writes=(d.regs[0],)))
        else:
            t0, t1 = self.alloc_val("u32", temp=True), self.alloc_val("u32", temp=True)
            self.emit(Op(lambda wr, rd, wait, stall, r=t0.r0, s=32 - sh, c=lhs.regs[0]: isa.encode_shf_r_u32_hi_i(r, s, c, stall=stall, wait=wait), reads=(lhs.regs[0],), writes=(t0.r0,)))
            self.emit(Op(lambda wr, rd, wait, stall, r=t1.r0, a=lhs.regs[1], s=sh: isa.encode_shf_l_i(r, a, s, stall=stall, wait=wait), reads=(lhs.regs[1],), writes=(t1.r0,)))
            self.emit(Op(lambda wr, rd, wait, stall, r=d.regs[1], a=t1.r0, b=t0.r0: isa.encode_lop3_r(r, a, b, lut=0xFC, stall=stall, wait=wait), reads=(t1.r0, t0.r0), writes=(d.regs[1],)))
            self.emit(Op(lambda wr, rd, wait, stall, r=d.regs[0], a=lhs.regs[0], s=sh: isa.encode_shf_l_i(r, a, s, stall=stall, wait=wait), reads=(lhs.regs[0],), writes=(d.regs[0],)))
        return d

    def eval_bin(self, op, lhs_e, rhs_e, hint_dst=None):
        if op in CMP_MAP:
            d = self.dst_for("u32", hint_dst, non_f32=True)
            pred = self.eval_cmp_val(self.eval_expr(lhs_e), rhs_e, op, pred=1)
            one = self.alloc_val("u32", temp=True)
            self.emit(Op(lambda wr, rd, wait, stall, r=one.r0: isa.encode_mov_i(r, 1, stall=stall, wait=wait), writes=(one.r0,)))
            self.emit(Op(lambda wr, rd, wait, stall, r=d.r0, a=one.r0, p=pred: isa.encode_sel_i(r, a, 0, p, stall=stall, wait=wait), reads=(one.r0,), preads=(pred,), writes=(d.r0,)))
            return d
        if op in ("&&", "||"):
            d = self.dst_for("u32", hint_dst, non_f32=True)
            if self._expr_has_load(rhs_e):
                lbl_short, lbl_end = self.new_label("SC_VAL_SHORT"), self.new_label("SC_VAL_END")
                conv_bar, lbl_reconv = self._begin_bssy()
                self.emit_branch_cond(lhs_e, lbl_short, op == "||")
                self.push_temps()
                p2 = self.eval_cond(rhs_e, pred=1)
                one = self.alloc_val("u32", temp=True)
                self.emit(Op(lambda wr, rd, wait, stall, r=one.r0: isa.encode_mov_i(r, 1, stall=stall, wait=wait), writes=(one.r0,)))
                self.emit(Op(lambda wr, rd, wait, stall, r=d.r0, a=one.r0, p=p2: isa.encode_sel_i(r, a, 0, p, stall=stall, wait=wait), reads=(one.r0,), preads=(p2,), writes=(d.r0,)))
                self.pop_temps(keep=d)
                self.emit(Op(lambda delta, wr, rd, wait, stall: isa.encode_bra(delta, stall=stall, wait=wait), is_branch=True, target_label=lbl_end))
                self.emit_label(lbl_short)
                self.emit(Op(lambda wr, rd, wait, stall, r=d.r0, im=(0 if op == "&&" else 1): isa.encode_mov_i(r, im, stall=stall, wait=wait), writes=(d.r0,)))
                self._end_bssy(lbl_end, conv_bar, lbl_reconv)
                return d
            p1 = self.eval_cond(lhs_e, pred=1)
            t1, one = self.alloc_val("u32", temp=True), self.alloc_val("u32", temp=True)
            self.emit(Op(lambda wr, rd, wait, stall, r=one.r0: isa.encode_mov_i(r, 1, stall=stall, wait=wait), writes=(one.r0,)))
            self.emit(Op(lambda wr, rd, wait, stall, r=t1.r0, a=one.r0, p=p1: isa.encode_sel_i(r, a, 0, p, stall=stall, wait=wait), reads=(one.r0,), preads=(p1,), writes=(t1.r0,)))
            p2 = self.eval_cond(rhs_e, pred=1)
            t2 = self.alloc_val("u32", temp=True)
            self.emit(Op(lambda wr, rd, wait, stall, r=t2.r0, a=one.r0, p=p2: isa.encode_sel_i(r, a, 0, p, stall=stall, wait=wait), reads=(one.r0,), preads=(p2,), writes=(t2.r0,)))
            lut = 0xC0 if op == "&&" else 0xFC
            self.emit(Op(lambda wr, rd, wait, stall, r=d.r0, a=t1.r0, b=t2.r0, l=lut: isa.encode_lop3_r(r, a, b, lut=l, stall=stall, wait=wait), reads=(t1.r0, t2.r0), writes=(d.r0,)))
            return d
        lhs, rc = self.eval_expr(lhs_e), try_eval_const(rhs_e, self.consts)
        if lhs.vtype == "f32":
            if rc is not None and not isinstance(rc, float):
                raise self._err("E_TYPE", f"mixed f32 and integer constant {rc} with operator {op!r}")
            d = self.dst_for("f32", hint_dst)
            if op == "/":
                rhs = self.eval_expr(rhs_e)
                if rhs.vtype != "f32": raise self._err("E_TYPE", f"mixed f32 and {rhs.vtype} with operator '/'")
                inv = self.alloc_val("f32", temp=True)
                self.emit(Op(lambda wr, rd, wait, stall, r=inv.r0, b=rhs.r0: isa.encode_mufu(r, b, op=isa.MUFU_RCP, wr=wr, stall=stall, wait=wait), reads=(rhs.r0,), writes=(inv.r0,), var_lat=True))
                self.emit(Op(lambda wr, rd, wait, stall, r=d.r0, a=lhs.r0, b=inv.r0: isa.encode_fmul_r(r, a, b, stall=stall, wait=wait), reads=(lhs.r0, inv.r0), writes=(d.r0,)))
                return d
            if op not in ("+", "-", "*"): raise self._err("E_TYPE", f"unsupported f32 op {op!r}")
            if rc is not None:
                fv = -float(rc) if op == "-" else float(rc)
                fn = isa.encode_fmul_i if op == "*" else isa.encode_fadd_i
                self.emit(Op(lambda wr, rd, wait, stall, r=d.r0, a=lhs.r0, f=fv, enc=fn: enc(r, a, f, stall=stall, wait=wait), reads=(lhs.r0,), writes=(d.r0,), pipe="fp32"))
                return d
            rhs = self.eval_expr(rhs_e)
            if rhs.vtype != "f32": raise self._err("E_TYPE", f"mixed f32 and {rhs.vtype} with operator {op!r}")
            if op == "-":
                self.emit(Op(lambda wr, rd, wait, stall, r=d.r0, a=lhs.r0, b=rhs.r0: isa.encode_fadd_r(r, a, b, neg_b=True, stall=stall, wait=wait), reads=(lhs.r0, rhs.r0), writes=(d.r0,), pipe="fp32"))
            else:
                fn = isa.encode_fmul_r if op == "*" else isa.encode_fadd_r
                self.emit(Op(lambda wr, rd, wait, stall, r=d.r0, a=lhs.r0, b=rhs.r0, enc=fn: enc(r, a, b, stall=stall, wait=wait), reads=(lhs.r0, rhs.r0), writes=(d.r0,), pipe="fp32"))
            return d
        if rc is not None and isinstance(rc, float):
            raise self._err("E_TYPE", f"mixed {lhs.vtype} and float constant {rc} with operator {op!r}")
        rhs_eval = None
        rc64 = isinstance(rc, int) and (rc > 0xFFFFFFFF or rc < -0x80000000)
        if lhs.vtype != "u64" and rc is None:
            rhs_eval = self.eval_expr(rhs_e)
            if rhs_eval.vtype == "f32":
                raise self._err("E_TYPE", f"mixed {lhs.vtype} and f32 with operator {op!r}")
        if lhs.vtype == "u64" or rc64 or (rhs_eval is not None and rhs_eval.vtype == "u64"):
            lhs = self._as_u64(lhs)
            d = self.dst_for("u64", hint_dst)
            if op in ("+", "-"):
                rhs = self._const_u64(int(rc)) if rc is not None else self._as_u64(rhs_eval if rhs_eval is not None else self.eval_expr(rhs_e))
                if rhs.vtype == "f32": raise self._err("E_TYPE", f"mixed u64 and f32 with operator {op!r}")
                self.emit(Op(lambda wr, rd, wait, stall, r=d.r0, a=lhs.r0, b=rhs.r0, nb=(op == "-"): isa.encode_iadd64(r, a, b, neg_b=nb, stall=stall, wait=wait), reads=lhs.regs + rhs.regs, writes=d.regs, fixed_lat=8, pipe="int64"))
                return d
            if op in ("&", "|", "^"):
                lut = {"&": 0xC0, "|": 0xFC, "^": 0x3C}[op]
                if rc is not None:
                    self.emit(Op(lambda wr, rd, wait, stall, r=d.regs[0], a=lhs.regs[0], i=int(rc) & 0xFFFFFFFF, l=lut: isa.encode_lop3_i(r, a, i, lut=l, stall=stall, wait=wait), reads=(lhs.regs[0],), writes=(d.regs[0],)))
                    self.emit(Op(lambda wr, rd, wait, stall, r=d.regs[1], a=lhs.regs[1], i=(int(rc) >> 32) & 0xFFFFFFFF, l=lut: isa.encode_lop3_i(r, a, i, lut=l, stall=stall, wait=wait), reads=(lhs.regs[1],), writes=(d.regs[1],)))
                else:
                    rhs = self._as_u64(rhs_eval if rhs_eval is not None else self.eval_expr(rhs_e))
                    if rhs.vtype == "f32": raise self._err("E_TYPE", f"mixed u64 and f32 with operator {op!r}")
                    for dr, lr, rr in zip(d.regs, lhs.regs, rhs.regs):
                        self.emit(Op(lambda wr, rd, wait, stall, r=dr, a=lr, b=rr, l=lut: isa.encode_lop3_r(r, a, b, lut=l, stall=stall, wait=wait), reads=(lr, rr), writes=(dr,)))
                return d
            if op in ("<<", ">>") and rc is not None:
                sh = int(rc)
                if sh < 0 or sh >= 64: raise self._err("E_SHIFT_RANGE", f"u64 shift count {sh} out of range 0..63")
                if sh == 0: return lhs
                if op == "<<":
                    return self._emit_u64_shl_const(lhs, sh, dst=d)
                else:
                    if sh >= 32:
                        if sh == 32: self.emit(Op(lambda wr, rd, wait, stall, r=d.regs[0], s=lhs.regs[1]: isa.encode_mov_r(r, s, stall=stall, wait=wait), reads=(lhs.regs[1],), writes=(d.regs[0],)))
                        else: self.emit(Op(lambda wr, rd, wait, stall, r=d.regs[0], s=sh - 32, c=lhs.regs[1]: isa.encode_shf_r_u32_hi_i(r, s, c, stall=stall, wait=wait), reads=(lhs.regs[1],), writes=(d.regs[0],)))
                        self.emit(Op(lambda wr, rd, wait, stall, r=d.regs[1]: isa.encode_mov_i(r, 0, stall=stall, wait=wait), writes=(d.regs[1],)))
                    else:
                        t0, t1 = self.alloc_val("u32", temp=True), self.alloc_val("u32", temp=True)
                        self.emit(Op(lambda wr, rd, wait, stall, r=t0.r0, s=sh, c=lhs.regs[0]: isa.encode_shf_r_u32_hi_i(r, s, c, stall=stall, wait=wait), reads=(lhs.regs[0],), writes=(t0.r0,)))
                        self.emit(Op(lambda wr, rd, wait, stall, r=t1.r0, a=lhs.regs[1], s=32 - sh: isa.encode_shf_l_i(r, a, s, stall=stall, wait=wait), reads=(lhs.regs[1],), writes=(t1.r0,)))
                        self.emit(Op(lambda wr, rd, wait, stall, r=d.regs[0], a=t0.r0, b=t1.r0: isa.encode_lop3_r(r, a, b, lut=0xFC, stall=stall, wait=wait), reads=(t0.r0, t1.r0), writes=(d.regs[0],)))
                        self.emit(Op(lambda wr, rd, wait, stall, r=d.regs[1], s=sh, c=lhs.regs[1]: isa.encode_shf_r_u32_hi_i(r, s, c, stall=stall, wait=wait), reads=(lhs.regs[1],), writes=(d.regs[1],)))
                return d
            if op == "/": raise self._err("E_INT_DIV", "runtime integer division is not supported on u64")
            raise self._err("E_UNSUPPORTED_OP", f"unsupported u64 op {op!r}")
        res_t = "i32" if (lhs.vtype == "i32" or (rhs_eval is not None and rhs_eval.vtype == "i32")) else "u32"
        d = self.dst_for(res_t, hint_dst, non_f32=True)
        if op in ("+", "-", "*"):
            if rc is not None:
                im = (-int(rc) if op == "-" else int(rc)) & 0xFFFFFFFF
                fn = isa.encode_imad_i if op == "*" else isa.encode_iadd3_i
                self.emit(Op(lambda wr, rd, wait, stall, r=d.r0, a=lhs.r0, i=im, enc=fn: enc(r, a, i, stall=stall, wait=wait), reads=(lhs.r0,), writes=(d.r0,)))
                return d
            rhs = rhs_eval if rhs_eval is not None else self.eval_expr(rhs_e)
            if op == "-":
                self.emit(Op(lambda wr, rd, wait, stall, r=d.r0, a=lhs.r0, b=rhs.r0: isa.encode_iadd3_r(r, a, b, neg_b=True, stall=stall, wait=wait), reads=(lhs.r0, rhs.r0), writes=(d.r0,)))
            else:
                fn = isa.encode_imad_r if op == "*" else isa.encode_iadd3_r
                self.emit(Op(lambda wr, rd, wait, stall, r=d.r0, a=lhs.r0, b=rhs.r0, enc=fn: enc(r, a, b, stall=stall, wait=wait), reads=(lhs.r0, rhs.r0), writes=(d.r0,)))
            return d
        if op in ("<<", ">>"):
            sgn = (op == ">>" and lhs.vtype == "i32")
            if rc is not None:
                sh = int(rc)
                if sh < 0 or sh >= 32: raise self._err("E_SHIFT_RANGE", f"32-bit shift count {sh} out of range 0..31")
                if sh == 0: return lhs
                if op == "<<":
                    self.emit(Op(lambda wr, rd, wait, stall, r=d.r0, a=lhs.r0, s=sh: isa.encode_shf_l_i(r, a, s, stall=stall, wait=wait), reads=(lhs.r0,), writes=(d.r0,)))
                else:
                    self.emit(Op(lambda wr, rd, wait, stall, r=d.r0, s=sh, c=lhs.r0, sg=sgn: isa.encode_shf_r_u32_hi_i(r, s, c, stall=stall, wait=wait, signed=sg), reads=(lhs.r0,), writes=(d.r0,)))
                return d
            rhs = rhs_eval if rhs_eval is not None else self.eval_expr(rhs_e)
            if op == "<<":
                self.emit(Op(lambda wr, rd, wait, stall, r=d.r0, a=lhs.r0, b=rhs.r0: isa.encode_shf_l_r(r, a, b, stall=stall, wait=wait), reads=(lhs.r0, rhs.r0), writes=(d.r0,)))
            else:
                self.emit(Op(lambda wr, rd, wait, stall, r=d.r0, b=rhs.r0, c=lhs.r0, sg=sgn: isa.encode_shf_r_u32_hi_r(r, b, c, stall=stall, wait=wait, signed=sg), reads=(lhs.r0, rhs.r0), writes=(d.r0,)))
            return d
        if op in ("&", "|", "^"):
            lut = {"&": 0xC0, "|": 0xFC, "^": 0x3C}[op]
            if rc is not None:
                self.emit(Op(lambda wr, rd, wait, stall, r=d.r0, a=lhs.r0, i=int(rc) & 0xFFFFFFFF, l=lut: isa.encode_lop3_i(r, a, i, lut=l, stall=stall, wait=wait), reads=(lhs.r0,), writes=(d.r0,)))
            else:
                rhs = rhs_eval if rhs_eval is not None else self.eval_expr(rhs_e)
                self.emit(Op(lambda wr, rd, wait, stall, r=d.r0, a=lhs.r0, b=rhs.r0, l=lut: isa.encode_lop3_r(r, a, b, lut=l, stall=stall, wait=wait), reads=(lhs.r0, rhs.r0), writes=(d.r0,)))
            return d
        if op == "/": raise self._err("E_INT_DIV", "runtime integer division is not supported; use bit shifts or f32")
        raise self._err("E_UNSUPPORTED_OP", f"unsupported integer op {op!r}")

    def _emit_hadd2_quad(self, d, h0, h1):
        for i, (hr, hi_h) in enumerate(((h0.r0, False), (h0.r0, True), (h1.r0, False), (h1.r0, True))):
            self.emit(Op(lambda wr, rd, wait, stall, r=d.regs[i], rb=hr, hh=hi_h: isa.encode_hadd2_f32_half(r, rb, hi_half=hh, stall=stall, wait=wait), reads=(hr,), writes=(d.regs[i],), pipe="fp32"))

    def eval_call(self, name, args, hint_dst=None):
        self._check_arity(name, args)
        if name in SR_CALLS: return self.get_sr(name)
        if name in ("pdl_wait", "acqbulk"):
            self.emit(Op(lambda wr, rd, wait, stall: isa.encode_acqbulk(stall=stall, wait=wait), is_bar=True))
            return Val("u32", (isa.RZ,))
        if name in ("pdl_release", "preexit"):
            self.has_preexit = True
            return Val("u32", (isa.RZ,))
        if name in ("membar_sys", "membar_all_sys", "membar_all_gpu"):
            mb = {"membar_sys": isa.MEMBAR_SC_SYS, "membar_all_sys": isa.MEMBAR_ALL_SYS, "membar_all_gpu": isa.MEMBAR_ALL_GPU}[name]
            self.emit(Op(lambda wr, rd, wait, stall, m=mb: isa.encode_membar(m, stall=max(stall, 6), wait=wait), is_bar=True))
            return Val("u32", (isa.RZ,))
        if name == "errbar":
            self.emit(Op(lambda wr, rd, wait, stall: isa.encode_errbar(stall=max(stall, 6), wait=wait), is_bar=True))
            self.emit(Op(lambda wr, rd, wait, stall: isa.encode_cgaerrbar(stall=max(stall, 6), wait=wait), is_bar=True))
            return Val("u32", (isa.RZ,))
        if name == "cctl_ivall":
            self.emit(Op(lambda wr, rd, wait, stall: isa.encode_cctl_ivall(stall=max(stall, 6), wait=wait), is_bar=True))
            return Val("u32", (isa.RZ,))
        if name in ("stg64_rel_sys", "stg64_rel_gpu", "stg32_rel_sys"):
            ptr, off = self.eval_addr_offset(args[0])
            val = self.eval_expr(args[1])
            is64 = name.startswith("stg64_")
            if is64 and len(val.regs) == 1: val = self._as_u64(val)
            is_sys = name.endswith("_sys")
            mb = isa.MEMBAR_ALL_SYS if is_sys else isa.MEMBAR_ALL_GPU
            wb = isa.STG_W_64 if is64 else isa.STG_W_32
            cb = isa.STG_CACHE_STRONG_SYS if is_sys else isa.STG_CACHE_STRONG_GPU
            ur, addr_reads = self.ur_desc, (ptr.regs[0], ptr.regs[1])
            self.recent_mem_addr = set(addr_reads)
            self.emit(Op(lambda wr, rd, wait, stall, m=mb: isa.encode_membar(m, stall=max(stall, 6), wait=wait), is_bar=True))
            self.emit(Op(lambda wr, rd, wait, stall: isa.encode_errbar(stall=max(stall, 6), wait=wait), is_bar=True))
            self.emit(Op(lambda wr, rd, wait, stall: isa.encode_cgaerrbar(stall=max(stall, 6), wait=wait), is_bar=True))
            self.emit(Op(lambda wr, rd, wait, stall, pa=ptr.regs[0], rv=val.regs[0], u=ur, w=wb, c=cb, o=off: isa.encode_stg(pa, rv, u, width_bits=w, cache=c, offset=o, rd=rd, stall=stall, wait=wait), reads=addr_reads + val.regs, mem_addr_reads=addr_reads + val.regs, ureads=(ur, ur + 1), is_store=True, is_bar=True))
            return Val("u32", (isa.RZ,))
        if name == "globaltimer_u64":
            d = self.dst_for("u64", hint_dst)
            self.emit(Op(lambda wr, rd, wait, stall, r=d.r0: isa.encode_cs2r_globaltimer(r, stall=stall, wait=wait), writes=d.regs, fixed_lat=15))
            return d
        if name in ("atomg_add_u64", "atomg_max_u64"):
            ptr, val = self.eval_expr(args[0]), self._as_u64(self.eval_expr(args[1]))
            ur, d = self.ur_desc, self.dst_for("u64", hint_dst)
            ob = isa.ATOMG_ADD_64_GPU if name == "atomg_add_u64" else isa.ATOMG_MAX_64_GPU
            addr_reads = ptr.regs + val.regs
            self.recent_mem_addr = set(addr_reads)
            self.emit(Op(lambda wr, rd, wait, stall, r=d.r0, pa=ptr.regs[0], rv=val.regs[0], u=ur, o=ob: isa.encode_atomg_u32(r, pa, rv, u, op_bits=o, wr=wr, rd_bar=rd, stall=stall, wait=wait), reads=addr_reads, writes=d.regs, mem_addr_reads=addr_reads, ureads=(ur, ur + 1), var_lat=True, is_store=True))
            return d
        if name == "atomg_cas_u64":
            ptr, off = self.eval_addr_offset(args[0])
            cmpv, val = self._as_u64(self.eval_expr(args[1])), self._as_u64(self.eval_expr(args[2]))
            d = self.dst_for("u64", hint_dst)
            addr_reads = ptr.regs + cmpv.regs + val.regs
            self.recent_mem_addr = set(addr_reads)
            self.emit(Op(lambda wr, rd, wait, stall, r=d.r0, pa=ptr.regs[0], rc=cmpv.regs[0], rv=val.regs[0], o=off: isa.encode_atomg_cas_u64(r, pa, rc, rv, offset=o, wr=wr, rd_bar=rd, stall=stall, wait=wait), reads=addr_reads, writes=d.regs, mem_addr_reads=addr_reads, var_lat=True, is_store=True))
            return d
        if name == "ballot":
            pred = self.eval_cond(args[0], pred=2)
            d = self.dst_for("u32", hint_dst, non_f32=True)
            self.emit(Op(lambda wr, rd, wait, stall: isa.encode_warpsync_all(stall=stall, wait=wait), is_bar=True))
            self.emit(Op(lambda wr, rd, wait, stall, r=d.r0, p=pred: isa.encode_vote_any(r, p, stall=stall, wait=wait), preads=(pred,), writes=(d.r0,), fixed_lat=13))
            return d
        if name in ("popc", "brev", "ctz", "bswap32"):
            a, d = self.eval_expr(args[0]), self.dst_for("u32", hint_dst, non_f32=True)
            if name == "popc": self.emit(Op(lambda wr, rd, wait, stall, r=d.r0, b=a.r0: isa.encode_popc(r, b, wr=wr, stall=stall, wait=wait), reads=(a.r0,), writes=(d.r0,), var_lat=True))
            elif name == "brev": self.emit(Op(lambda wr, rd, wait, stall, r=d.r0, b=a.r0: isa.encode_brev(r, b, wr=wr, stall=stall, wait=wait), reads=(a.r0,), writes=(d.r0,), var_lat=True))
            elif name == "ctz":
                tmp = self.alloc_val("u32", temp=True)
                self.emit(Op(lambda wr, rd, wait, stall, r=tmp.r0, b=a.r0: isa.encode_brev(r, b, wr=wr, stall=stall, wait=wait), reads=(a.r0,), writes=(tmp.r0,), var_lat=True))
                self.emit(Op(lambda wr, rd, wait, stall, r=d.r0, b=tmp.r0: isa.encode_flo_u32_sh(r, b, wr=wr, stall=stall, wait=wait), reads=(tmp.r0,), writes=(d.r0,), var_lat=True))
            else: self.emit(Op(lambda wr, rd, wait, stall, r=d.r0, x=a.r0: isa.encode_prmt_i(r, x, 0x0123, isa.RZ, stall=stall, wait=wait), reads=(a.r0,), writes=(d.r0,)))
            return d
        if name == "bswap64":
            a, d = self._as_u64(self.eval_expr(args[0])), self.dst_for("u64", hint_dst)
            t0 = self.alloc_val("u32", temp=True)
            self.emit(Op(lambda wr, rd, wait, stall, r=t0.r0, x=a.regs[1]: isa.encode_prmt_i(r, x, 0x0123, isa.RZ, stall=stall, wait=wait), reads=(a.regs[1],), writes=(t0.r0,)))
            self.emit(Op(lambda wr, rd, wait, stall, r=d.regs[1], x=a.regs[0]: isa.encode_prmt_i(r, x, 0x0123, isa.RZ, stall=stall, wait=wait), reads=(a.regs[0],), writes=(d.regs[1],)))
            self.emit(Op(lambda wr, rd, wait, stall, r=d.regs[0], s=t0.r0: isa.encode_mov_r(r, s, stall=stall, wait=wait), reads=(t0.r0,), writes=(d.regs[0],)))
            return d
        if name == "nanosleep":
            ns = self._const_int(args[0], "nanosleep duration")
            self.emit(Op(lambda wr, rd, wait, stall, im=ns: isa.encode_nanosleep(im, stall=max(stall, 5), wait=wait), is_bar=True))
            return Val("u32", (isa.RZ,))
        if name == "u64_pack":
            lo, hi = self.eval_expr(args[0]), self.eval_expr(args[1])
            return self._emit_pack("u64", (lo.r0, hi.r0), hint_dst)
        if name in ("u64_lo", "u64_hi"):
            v = self._as_u64(self.eval_expr(args[0]))
            return Val("u32", (v.regs[0 if name == "u64_lo" else 1],))
        if name == "u32_to_u64":
            return self._as_u64(self.eval_expr(args[0]))
        if name == "mul_wide_u32":
            a, bc, d = self.eval_expr(args[0]), try_eval_const(args[1], self.consts), self.dst_for("u64", hint_dst)
            if bc is not None:
                self.emit(Op(lambda wr, rd, wait, stall, r=d.r0, ra=a.r0, im=int(bc) & 0xFFFFFFFF: isa.encode_imad_wide_i(r, ra, im, isa.RZ, stall=stall, wait=wait), reads=(a.r0,), writes=d.regs, fixed_lat=8, pipe="int64"))
            else:
                b = self.eval_expr(args[1])
                self.emit(Op(lambda wr, rd, wait, stall, r=d.r0, ra=a.r0, rb=b.r0: isa.encode_imad_wide_r(r, ra, rb, isa.RZ, stall=stall, wait=wait), reads=(a.r0, b.r0), writes=d.regs, fixed_lat=8, pipe="int64"))
            return d
        if name == "shfl_idx_u64":
            v, lane_c = self._as_u64(self.eval_expr(args[0])), try_eval_const(args[1], self.consts)
            d = self.dst_for("u64", hint_dst)
            if lane_c is not None and int(lane_c) == 0:
                self.emit(Op(lambda wr, rd, wait, stall: isa.encode_warpsync_all(stall=stall, wait=wait), is_bar=True))
                for dr, sr in zip(d.regs, v.regs):
                    self.emit(Op(lambda wr, rd, wait, stall, r=dr, a=sr: isa.encode_shfl_idx(r, a, isa.RZ, wr=wr, stall=stall, wait=wait), reads=(sr,), writes=(dr,), var_lat=True))
            else:
                lv = self.eval_expr(args[1])
                self.emit(Op(lambda wr, rd, wait, stall: isa.encode_warpsync_all(stall=stall, wait=wait), is_bar=True))
                for dr, sr in zip(d.regs, v.regs):
                    self.emit(Op(lambda wr, rd, wait, stall, r=dr, a=sr, l=lv.r0: isa.encode_shfl_idx(r, a, l, wr=wr, stall=stall, wait=wait), reads=(sr, lv.r0), writes=(dr,), var_lat=True))
            return d
        if name == "shfl_xor_u64":
            v, mask, d = self._as_u64(self.eval_expr(args[0])), self._const_int(args[1], "shfl_xor_u64 mask"), self.dst_for("u64", hint_dst)
            self.emit(Op(lambda wr, rd, wait, stall: isa.encode_warpsync_all(stall=stall, wait=wait), is_bar=True))
            for dr, sr in zip(d.regs, v.regs):
                self.emit(Op(lambda wr, rd, wait, stall, r=dr, a=sr, m=mask: isa.encode_shfl_bfly(r, a, m, wr=wr, stall=stall, wait=wait), reads=(sr,), writes=(dr,), var_lat=True))
            return d
        if name == "membar_gpu":
            self.emit(Op(lambda wr, rd, wait, stall: isa.encode_membar(isa.MEMBAR_SC_GPU, stall=max(stall, 6), wait=wait), is_bar=True))
            self.emit(Op(lambda wr, rd, wait, stall: isa.encode_cctl_ivall(stall=max(stall, 6), wait=wait), is_bar=True))
            return Val("u32", (isa.RZ,))
        if name in ("atomg_add_u32", "atomg_max_u32", "atomg_exch_u32"):
            ptr, val = self.eval_expr(args[0]), self.eval_expr(args[1])
            ur, d = self.ur_desc, self.dst_for("u32", hint_dst)
            ob = {"atomg_add_u32": isa.ATOMG_ADD_GPU, "atomg_max_u32": isa.ATOMG_MAX_GPU, "atomg_exch_u32": isa.ATOMG_EXCH_GPU}[name]
            addr_reads = (ptr.regs[0], ptr.regs[1], val.r0)
            self.recent_mem_addr = set(addr_reads)
            self.emit(Op(lambda wr, rd, wait, stall, r=d.r0, pa=ptr.regs[0], rv=val.r0, u=ur, o=ob: isa.encode_atomg_u32(r, pa, rv, u, op_bits=o, wr=wr, rd_bar=rd, stall=stall, wait=wait), reads=addr_reads, writes=(d.r0,), mem_addr_reads=addr_reads, ureads=(ur, ur + 1), var_lat=True, is_store=True))
            return d
        if name == "ldgsts128":
            base_off, _, elem_bytes, _ = self._smem_lookup(args[0])
            idx_c = try_eval_const(args[1], self.consts)
            ptr, goff = self.eval_addr_offset(args[2])
            ur, rsm = self.ur_desc, self.alloc_val("u32", temp=True)
            if idx_c is not None:
                self.emit(Op(lambda wr, rd, wait, stall, r=rsm.r0, im=(base_off + int(idx_c) * elem_bytes) & 0xFFFFFFFF: isa.encode_mov_i(r, im, stall=stall, wait=wait), writes=(rsm.r0,)))
            else:
                idx_v = self.eval_expr(args[1])
                self.emit(Op(lambda wr, rd, wait, stall, r=rsm.r0, a=idx_v.r0, eb=elem_bytes: isa.encode_imad_i(r, a, eb, stall=stall, wait=wait), reads=(idx_v.r0,), writes=(rsm.r0,)))
                if base_off != 0:
                    self.emit(Op(lambda wr, rd, wait, stall, r=rsm.r0, a=rsm.r0, bo=base_off: isa.encode_iadd3_i(r, a, bo, stall=stall, wait=wait), reads=(rsm.r0,), writes=(rsm.r0,)))
            addr_reads = (ptr.regs[0], ptr.regs[1], rsm.r0)
            self.recent_mem_addr = set(addr_reads)
            self.emit(Op(lambda wr, rd, wait, stall, sm=rsm.r0, pa=ptr.regs[0], u=ur, o=goff: isa.encode_ldgsts128(sm, pa, u, offset=o, rd_bar=rd, stall=stall, wait=wait), reads=addr_reads, mem_addr_reads=addr_reads, ureads=(ur, ur + 1), is_store=True))
            return Val("u32", (isa.RZ,))
        if name in ("ldgsts128_z", "ldgsts128_addr"):
            rsm, (ptr, goff) = self.eval_expr(args[0]), self.eval_addr_offset(args[1])
            ur = self.ur_desc
            if name == "ldgsts128_addr" or try_eval_const(args[2], self.consts) == 1: zp = isa.PT
            else: zp = self.eval_cond(args[2], pred=1 + (self._zpred & 3)); self._zpred += 1
            addr_reads = (ptr.regs[0], ptr.regs[1], rsm.r0)
            self.recent_mem_addr = set(addr_reads)
            self.emit(Op(lambda wr, rd, wait, stall, sm=rsm.r0, pa=ptr.regs[0], u=ur, o=goff, z=zp: isa.encode_ldgsts128(sm, pa, u, offset=o, zfill_pred=z, rd_bar=rd, stall=stall, wait=wait), reads=addr_reads, preads=(zp,) if zp != isa.PT else (), mem_addr_reads=addr_reads, ureads=(ur, ur + 1), is_store=True))
            return Val("u32", (isa.RZ,))
        if name == "ldgsts32":
            rsm, (ptr, goff) = self.eval_expr(args[0]), self.eval_addr_offset(args[1])
            ur = self.ur_desc
            addr_reads = (ptr.regs[0], ptr.regs[1], rsm.r0)
            self.recent_mem_addr = set(addr_reads)
            self.emit(Op(lambda wr, rd, wait, stall, sm=rsm.r0, pa=ptr.regs[0], u=ur, o=goff: isa.encode_ldgsts32(sm, pa, u, offset=o, rd_bar=rd, stall=stall, wait=wait), reads=addr_reads, mem_addr_reads=addr_reads, ureads=(ur, ur + 1), is_store=True))
            return Val("u32", (isa.RZ,))
        if name in ("ldsm_x4", "ldsm_x4_t"):
            ra, d, tr = self.eval_expr(args[0]), self.dst_for("u32x4", hint_dst), (name == "ldsm_x4_t")
            self.emit(Op(lambda wr, rd, wait, stall, r=d.r0, a=ra.r0, t=tr: isa.encode_ldsm_x4(r, a, trans=t, wr=wr, rd_bar=rd, stall=stall, wait=wait), reads=(ra.r0,), mem_addr_reads=(ra.r0,), writes=d.regs, var_lat=True))
            return d
        if name == "ldsm_x2":
            ra, d = self.eval_expr(args[0]), self.dst_for("u32x2", hint_dst)
            self.emit(Op(lambda wr, rd, wait, stall, r=d.r0, a=ra.r0: isa.encode_ldsm_x2(r, a, wr=wr, rd_bar=rd, stall=stall, wait=wait), reads=(ra.r0,), mem_addr_reads=(ra.r0,), writes=d.regs, var_lat=True))
            return d
        if name in ("lds32_addr", "lds8_addr", "lds128_addr"):
            ra = self.eval_expr(args[0])
            d = self.dst_for("u32x4" if name == "lds128_addr" else "u32", hint_dst, any_scalar=(name != "lds128_addr"))
            fn = {"lds8_addr": isa.encode_lds_u8, "lds32_addr": isa.encode_lds, "lds128_addr": isa.encode_lds128}[name]
            self.emit(Op(lambda wr, rd, wait, stall, r=d.r0, a=ra.r0, enc=fn: enc(r, a, wr=wr, rd_bar=rd, stall=stall, wait=wait), reads=(ra.r0,), mem_addr_reads=(ra.r0,), writes=d.regs, var_lat=True))
            return d
        if name == "prmt_i":
            lo_v, hi_v, sel = self.eval_expr(args[0]), self.eval_expr(args[1]), self._const_int(args[2], "prmt_i selector") & 0xFFFF
            d = self.dst_for("u32", hint_dst, any_scalar=True)
            self.emit(Op(lambda wr, rd, wait, stall, r=d.r0, a=lo_v.r0, c=hi_v.r0, s=sel: isa.encode_prmt_i(r, a, s, c, stall=stall, wait=wait), reads=(lo_v.r0, hi_v.r0), writes=(d.r0,)))
            return d
        if name == "ldgdepbar":
            self.emit(Op(lambda wr, rd, wait, stall: isa.encode_ldgdepbar(wr=0, stall=stall, wait=wait), is_bar=True, forced_wr=0))
            return Val("u32", (isa.RZ,))
        if name == "depbar_le":
            cnt = self._const_int(args[0], "depbar_le count")
            self.emit(Op(lambda wr, rd, wait, stall, c=cnt: isa.encode_depbar_le(count=c, stall=max(stall, 7), wait=wait), is_bar=True))
            return Val("u32", (isa.RZ,))
        if name in ("hmma16816_bf16", "hmma1688_tf32"):
            a, b, c, tf = self.eval_expr(args[0]), self.eval_expr(args[1]), self.eval_expr(args[2]), (name == "hmma1688_tf32")
            d = self.dst_for("f32x4", hint_dst)
            self.emit(Op(lambda wr, rd, wait, stall, dr=d.r0, ar=a.r0, br=b.r0, cr=c.r0, t=tf: isa.encode_hmma_16816_f32_bf16(dr, ar, br, cr, tf32=t, stall=stall, wait=wait), reads=a.regs + b.regs + c.regs, writes=d.regs, fixed_lat=28, pipe="mma"))
            return d
        if name in ("qmma_mxf8_e4m3", "qmma_mxf8_e2m1", "omma_mxf4"):
            a, b = self.eval_expr(args[0]), self.eval_expr(args[1])
            c_zero = try_eval_const(args[2], self.consts) == 0
            c = None if c_zero else self.eval_expr(args[2])
            sa, sb = self.eval_expr(args[3]), self.eval_expr(args[4])
            ba = self._const_int(args[5], f"{name} ba") if len(args) > 5 else 0
            bb = self._const_int(args[6], f"{name} bb") if len(args) > 6 else 0
            sel_imm = ((bb & 3) << 3) | (ba & 3)
            ur_s, ureads = isa.URZ, ()
            if sel_imm != 0:
                ur_s, ureads = self.ur_mma_sel, (self.ur_mma_sel,)
                self.emit(Op(lambda wr, rd, wait, stall, u=ur_s, im=sel_imm: isa.encode_umov_i(u, im, stall=stall, wait=wait), uwrites=(ur_s,), fixed_lat=6))
            d = self.dst_for("f32x4", hint_dst)
            cr = isa.RZ if c is None else c.r0
            reads = a.regs + b.regs + (() if c is None else c.regs) + (sa.r0, sb.r0)
            if name == "omma_mxf4":
                self.emit(Op(lambda wr, rd, wait, stall, dr=d.r0, ar=a.r0, br=b.r0, cr_=cr, sar=sa.r0, sbr=sb.r0, us=ur_s: isa.encode_omma_sf_mxf4(dr, ar, br, cr_, sar, sbr, ur_sel=us, stall=stall, wait=wait), reads=reads, ureads=ureads, writes=d.regs, fixed_lat=28, pipe="mma"))
            else:
                is_fp4 = name == "qmma_mxf8_e2m1"
                self.emit(Op(lambda wr, rd, wait, stall, dr=d.r0, ar=a.r0, br=b.r0, cr_=cr, sar=sa.r0, sbr=sb.r0, us=ur_s, fp4=is_fp4: isa.encode_qmma_sf(dr, ar, br, cr_, sar, sbr, ur_sel=us, e2m1_b=fp4, stall=stall, wait=wait), reads=reads, ureads=ureads, writes=d.regs, fixed_lat=28, pipe="mma"))
            return d
        if name == "cluster_sync":
            self.emit(Op(lambda wr, rd, wait, stall: isa.encode_warpsync_all(stall=stall, wait=wait), is_bar=True))
            self.emit(Op(lambda wr, rd, wait, stall: isa.encode_membar(isa.MEMBAR_ALL_GPU, stall=max(stall, 6), wait=wait), is_bar=True))
            self.emit(Op(lambda wr, rd, wait, stall: isa.encode_errbar(stall=max(stall, 6), wait=wait), is_bar=True))
            self.emit(Op(lambda wr, rd, wait, stall: isa.encode_cgaerrbar(stall=max(stall, 6), wait=wait), is_bar=True))
            self.emit(Op(lambda wr, rd, wait, stall: isa.encode_ucgabar_arv(stall=max(stall, 6), wait=wait), is_bar=True))
            self.emit(Op(lambda wr, rd, wait, stall: isa.encode_ucgabar_wait(stall=max(stall, 6), wait=wait), is_bar=True))
            self.emit(Op(lambda wr, rd, wait, stall: isa.encode_cctl_ivall(stall=max(stall, 6), wait=wait), is_bar=True))
            return Val("u32", (isa.RZ,))
        if name == "cluster_lds32":
            base_off, vtype, elem_bytes, _ = self._smem_lookup(args[0])
            rk, idx_v = self.eval_expr(args[1]), self.eval_expr(args[2])
            addr, r_off, d, ur, ur_sw = self.alloc_val("u64", temp=True), self.alloc_val("u32", temp=True), self.dst_for(vtype, hint_dst, any_scalar=True), self.ur_desc, 7
            self.emit(Op(lambda wr, rd, wait, stall, r=r_off.r0, a=idx_v.r0, eb=elem_bytes: isa.encode_imad_i(r, a, eb, stall=stall, wait=wait), reads=(idx_v.r0,), writes=(r_off.r0,)))
            self.emit(Op(lambda wr, rd, wait, stall, r=r_off.r0, a=r_off.r0, bo=base_off: isa.encode_iadd3_i(r, a, bo, stall=stall, wait=wait), reads=(r_off.r0,), writes=(r_off.r0,)))
            self.emit(Op(lambda wr, rd, wait, stall, r=addr.regs[0], a=rk.r0: isa.encode_shf_l_i(r, a, 24, stall=stall, wait=wait), reads=(rk.r0,), writes=(addr.regs[0],)))
            self.emit(Op(lambda wr, rd, wait, stall, r=addr.regs[0], a=addr.regs[0], b=r_off.r0: isa.encode_iadd3_r(r, a, b, stall=stall, wait=wait), reads=(addr.regs[0], r_off.r0), writes=(addr.regs[0],)))
            self.emit(Op(lambda wr, rd, wait, stall, u=ur_sw: isa.encode_s2ur(u, isa.SR_SWINHI, wr=wr, stall=stall, wait=wait), uwrites=(ur_sw,), var_lat=True))
            self.emit(Op(lambda wr, rd, wait, stall, r=addr.regs[1], u=ur_sw: isa.encode_mov_u(r, u, stall=stall, wait=wait), ureads=(ur_sw,), writes=(addr.regs[1],)))
            addr_reads = (addr.regs[0], addr.regs[1])
            self.recent_mem_addr = set(addr_reads)
            self.emit(Op(lambda wr, rd, wait, stall, r=d.r0, pa=addr.regs[0], u=ur: isa.encode_ld_generic_32(r, pa, u, wr=wr, rd_bar=rd, stall=stall, wait=wait), reads=addr_reads, mem_addr_reads=addr_reads, ureads=(ur, ur + 1), writes=d.regs, var_lat=True))
            return d
        if name == "barrier":
            self.barriers = max(self.barriers, 1)
            self.emit(Op(lambda wr, rd, wait, stall: isa.encode_warpsync_all(stall=stall, wait=wait), is_bar=True))
            self.emit(Op(lambda wr, rd, wait, stall: isa.encode_bar_sync(0, stall=stall, wait=wait), is_bar=True))
            self.emit(Op(lambda wr, rd, wait, stall: isa.encode_nop(stall=max(stall, 1), yield_=True, wait=wait), is_bar=True))
            return Val("u32", (isa.RZ,))
        if name == "prefetch_l2": return Val("u32", (isa.RZ,))
        if name == "ptr_add":
            base = self._as_u64(self.eval_expr(args[0]))
            idx_c, str_c = try_eval_const(args[1], self.consts), try_eval_const(args[2], self.consts)
            if idx_c is not None and str_c is not None:
                byte_off = int(idx_c) * int(str_c)
                if byte_off == 0: return base
                d = hint_dst if (hint_dst is not None and hint_dst.vtype == "u64") else self.alloc_val("u64", temp=True, avoid=self.recent_mem_addr)
                if 0 <= byte_off <= 0xFFFFFFFF:
                    tmp = self.alloc_val("u32", temp=True)
                    self.emit(Op(lambda wr, rd, wait, stall, r=tmp.r0, im=byte_off: isa.encode_mov_i(r, im, stall=stall, wait=wait), writes=(tmp.r0,)))
                    self.emit(Op(lambda wr, rd, wait, stall, r=d.r0, a=tmp.r0, c=base.r0: isa.encode_imad_wide_i(r, a, 1, c, stall=stall, wait=wait), reads=(tmp.r0, base.regs[0], base.regs[1]), writes=d.regs, fixed_lat=8, pipe="int64"))
                else:
                    off64 = self._const_u64(byte_off)
                    self.emit(Op(lambda wr, rd, wait, stall, r=d.r0, a=base.r0, b=off64.r0: isa.encode_iadd64(r, a, b, stall=stall, wait=wait), reads=base.regs + off64.regs, writes=d.regs, fixed_lat=8, pipe="int64"))
                return d
            idx_v = self.eval_expr(args[1])
            str_v = None if str_c is not None else self.eval_expr(args[2])
            if str_c is not None and int(str_c) == 0:
                return base
            d = hint_dst if (hint_dst is not None and hint_dst.vtype == "u64") else self.alloc_val("u64", temp=True, avoid=self.recent_mem_addr)
            str_c_wide = str_c is not None and not (0 <= int(str_c) <= 0xFFFFFFFF)
            if idx_v.vtype == "u64" or (str_v is not None and str_v.vtype == "u64") or str_c_wide:
                idx64 = self._as_u64(idx_v)
                if str_c is not None and int(str_c) == 1:
                    prod = idx64
                elif str_c is not None and int(str_c) > 0 and (int(str_c) & (int(str_c) - 1)) == 0:
                    sh = int(str_c).bit_length() - 1
                    if sh >= 64:
                        return base
                    prod = self._emit_u64_shl_const(idx64, sh)
                else:
                    prod = self.alloc_val("u64", temp=True)
                    if str_c is not None:
                        blo, bhi = int(str_c) & 0xFFFFFFFF, (int(str_c) >> 32) & 0xFFFFFFFF
                        self.emit(Op(lambda wr, rd, wait, stall, r=prod.r0, a=idx64.regs[0], im=blo: isa.encode_imad_wide_i(r, a, im, isa.RZ, stall=stall, wait=wait), reads=(idx64.regs[0],), writes=prod.regs, fixed_lat=8, pipe="int64"))
                        self.emit(Op(lambda wr, rd, wait, stall, r=prod.regs[1], a=idx64.regs[1], im=blo, c=prod.regs[1]: isa.encode_imad_i(r, a, im, c, stall=stall, wait=wait), reads=(idx64.regs[1], prod.regs[1]), writes=(prod.regs[1],)))
                        if bhi != 0:
                            self.emit(Op(lambda wr, rd, wait, stall, r=prod.regs[1], a=idx64.regs[0], im=bhi, c=prod.regs[1]: isa.encode_imad_i(r, a, im, c, stall=stall, wait=wait), reads=(idx64.regs[0], prod.regs[1]), writes=(prod.regs[1],)))
                    else:
                        str64 = self._as_u64(str_v)
                        self.emit(Op(lambda wr, rd, wait, stall, r=prod.r0, a=idx64.regs[0], b=str64.regs[0]: isa.encode_imad_wide_r(r, a, b, isa.RZ, stall=stall, wait=wait), reads=(idx64.regs[0], str64.regs[0]), writes=prod.regs, fixed_lat=8, pipe="int64"))
                        self.emit(Op(lambda wr, rd, wait, stall, r=prod.regs[1], a=idx64.regs[1], b=str64.regs[0], c=prod.regs[1]: isa.encode_imad_r(r, a, b, c, stall=stall, wait=wait), reads=(idx64.regs[1], str64.regs[0], prod.regs[1]), writes=(prod.regs[1],)))
                        if str_v.vtype == "u64":
                            self.emit(Op(lambda wr, rd, wait, stall, r=prod.regs[1], a=idx64.regs[0], b=str64.regs[1], c=prod.regs[1]: isa.encode_imad_r(r, a, b, c, stall=stall, wait=wait), reads=(idx64.regs[0], str64.regs[1], prod.regs[1]), writes=(prod.regs[1],)))
                self.emit(Op(lambda wr, rd, wait, stall, r=d.r0, a=base.r0, b=prod.r0: isa.encode_iadd64(r, a, b, stall=stall, wait=wait), reads=base.regs + prod.regs, writes=d.regs, fixed_lat=8, pipe="int64"))
                return d
            if str_c is not None:
                self.emit(Op(lambda wr, rd, wait, stall, r=d.r0, a=idx_v.r0, im=int(str_c), c=base.r0: isa.encode_imad_wide_i(r, a, im, c, stall=stall, wait=wait), reads=(idx_v.r0, base.regs[0], base.regs[1]), writes=d.regs, fixed_lat=8, pipe="int64"))
            else:
                self.emit(Op(lambda wr, rd, wait, stall, r=d.r0, a=idx_v.r0, b=str_v.r0, c=base.r0: isa.encode_imad_wide_r(r, a, b, c, stall=stall, wait=wait), reads=(idx_v.r0, str_v.r0, base.regs[0], base.regs[1]), writes=d.regs, fixed_lat=8, pipe="int64"))
            return d
        if name in LOAD_CALLS:
            vtype, _ = LOAD_CALLS[name]
            d = hint_dst if (hint_dst is not None and len(hint_dst.regs) == TYPE_REGS[vtype]) else self.alloc_val(vtype, temp=True)
            self.emit_load_call(name, args, d)
            return d
        if name in STORE_CALLS:
            self.emit_store(name, args)
            return Val("u32", (isa.RZ,))
        if name in ("param_u32", "param_f32", "param_u64"):
            if args[0][0] != "ident" or args[0][1] not in self.param_offsets: raise self._err("E_UNDEF", f"undefined blob parameter {args[0]}")
            pname = args[0][1]
            c_off, _, pbytes = self.param_offsets[pname]
            boff, width = self._const_int(args[1], f"{name} offset"), 64 if name == "param_u64" else 32
            if boff < 0 or boff + width // 8 > pbytes or (boff % (width // 8)) != 0:
                raise self._err("E_PARAM_BOUNDS", f"{name} offset {boff} out of bounds or misaligned for {pname} ({pbytes}B)")
            d = self.dst_for({"param_u32": "u32", "param_f32": "f32", "param_u64": "u64"}[name], hint_dst)
            self.emit(Op(lambda wr, rd, wait, stall, r=d.r0, o=c_off + boff, w=width: isa.encode_ldc(r, o, width=w, wr=wr, stall=stall, wait=wait), writes=d.regs, var_lat=True))
            return d
        if name in ("dyn_lds32", "dyn_lds32_f32", "dyn_lds32_bf32", "dyn_lds128", "dyn_lds128_f32"):
            is128, eb = "128" in name, (1 if name == "dyn_lds32_bf32" else 4)
            vtype = ("f32x4" if is128 else "f32") if name.endswith("f32") else ("u32x4" if is128 else "u32")
            return self._emit_smem_load((self.smem_bytes + 15) & ~15, eb, args[0], self.dst_for(vtype, hint_dst, any_scalar=not is128), is_128=is128)
        if name in ("lo_u32x2", "hi_u32x2"):
            v = self.eval_expr(args[0])
            return Val("u32x2", v.regs[:2] if name[0] == "l" else v.regs[2:])
        if name == "smem_base":
            d, bo = self.dst_for("u32", hint_dst, non_f32=True), self._smem_lookup(args[0])[0]
            self.emit(Op(lambda wr, rd, wait, stall, r=d.r0, im=bo: isa.encode_mov_i(r, im, stall=stall, wait=wait), writes=(d.r0,))); return d
        if name == "dyn_smem_base":
            d, bo = self.dst_for("u32", hint_dst, non_f32=True), (self.smem_bytes + 15) & ~15
            self.emit(Op(lambda wr, rd, wait, stall, r=d.r0, im=bo: isa.encode_mov_i(r, im, stall=stall, wait=wait), writes=(d.r0,))); return d
        if name in ("lds128", "lds64", "lds32"):
            base_off, vtype, elem_bytes, _ = self._smem_lookup(args[0])
            if name == "lds128":
                return self._emit_smem_load(base_off, elem_bytes, args[1], self.dst_for("f32x4" if vtype == "f32" else "u32x4", hint_dst), is_128=True)
            if name == "lds64":
                return self._emit_smem_load(base_off, elem_bytes, args[1], self.dst_for("u64" if vtype == "u64" else "u32x2", hint_dst), is_64=True)
            return self._emit_smem_load(base_off, elem_bytes, args[1], self.dst_for(vtype, hint_dst, any_scalar=True))
        if name == "fma":
            d, a, bc, c = self.dst_for("f32", hint_dst), self.eval_expr(args[0]), try_eval_const(args[1], self.consts), self.eval_expr(args[2])
            if bc is not None:
                self.emit(Op(lambda wr, rd, wait, stall, r=d.r0, ra=a.r0, f=float(bc), rc=c.r0: isa.encode_ffma_i(r, ra, f, rc, stall=stall, wait=wait), reads=(a.r0, c.r0), writes=(d.r0,), pipe="fp32"))
            else:
                b = self.eval_expr(args[1])
                self.emit(Op(lambda wr, rd, wait, stall, r=d.r0, ra=a.r0, rb=b.r0, rc=c.r0: isa.encode_ffma_r(r, ra, rb, rc, stall=stall, wait=wait), reads=(a.r0, b.r0, c.r0), writes=(d.r0,), pipe="fp32"))
            return d
        if name in ("maxf", "minf"):
            a, b, d = self.eval_expr(args[0]), self.eval_expr(args[1]), self.dst_for("f32", hint_dst)
            self.emit(Op(lambda wr, rd, wait, stall, r=d.r0, ra=a.r0, rb=b.r0, m=(name == "maxf"): isa.encode_fmnmx_r(r, ra, rb, is_max=m, stall=stall, wait=wait), reads=(a.r0, b.r0), writes=(d.r0,)))
            return d
        if name == "fmul_rz":
            fc = try_eval_const(args[1], self.consts)
            if fc is None: raise self._err("E_CONST", "fmul_rz scale must be a compile-time constant")
            a, fv, d = self.eval_expr(args[0]), float(fc), self.dst_for("f32", hint_dst)
            self.emit(Op(lambda wr, rd, wait, stall, r=d.r0, ra=a.r0, f=fv: isa.encode_fmul_i(r, ra, f, rz=True, stall=stall, wait=wait), reads=(a.r0,), writes=(d.r0,), pipe="fp32")); return d
        if name == "fabsf":
            a, d = self.eval_expr(args[0]), self.dst_for("f32", hint_dst)
            self.emit(Op(lambda wr, rd, wait, stall, r=d.r0, ra=a.r0: isa.encode_lop3_i(r, ra, 0x7FFFFFFF, lut=0xC0, stall=stall, wait=wait), reads=(a.r0,), writes=(d.r0,), pipe="lop3")); return d
        if name in ("rcp", "rsqrt", "exp2_ftz", "lg2_ftz", "sin_ftz", "cos_ftz"):
            a, d, op = self.eval_expr(args[0]), self.dst_for("f32", hint_dst), {"rcp": isa.MUFU_RCP, "rsqrt": isa.MUFU_RSQ, "exp2_ftz": isa.MUFU_EX2, "lg2_ftz": isa.MUFU_LG2, "sin_ftz": isa.MUFU_SIN, "cos_ftz": isa.MUFU_COS}[name]
            self.emit(Op(lambda wr, rd, wait, stall, r=d.r0, rb=a.r0, o=op: isa.encode_mufu(r, rb, op=o, wr=wr, stall=stall, wait=wait), reads=(a.r0,), writes=(d.r0,), var_lat=True))
            return d
        if name == "expf_fast":
            a, scaled, d = self.eval_expr(args[0]), self.alloc_val("f32", temp=True), self.dst_for("f32", hint_dst)
            self.emit(Op(lambda wr, rd, wait, stall, r=scaled.r0, ra=a.r0: isa.encode_fmul_i(r, ra, 1.4426950408889634, stall=stall, wait=wait), reads=(a.r0,), writes=(scaled.r0,)))
            self.emit(Op(lambda wr, rd, wait, stall, r=d.r0, rb=scaled.r0: isa.encode_mufu(r, rb, op=isa.MUFU_EX2, wr=wr, stall=stall, wait=wait), reads=(scaled.r0,), writes=(d.r0,), var_lat=True))
            return d
        if name == "silu":
            x = self.eval_expr(args[0])
            t0, t1, t2, t3, d = self.alloc_val("f32", temp=True), self.alloc_val("f32", temp=True), self.alloc_val("f32", temp=True), self.alloc_val("f32", temp=True), self.dst_for("f32", hint_dst)
            self.emit(Op(lambda wr, rd, wait, stall, r=t0.r0, ra=x.r0: isa.encode_fmul_i(r, ra, -1.4426950408889634, stall=stall, wait=wait), reads=(x.r0,), writes=(t0.r0,)))
            self.emit(Op(lambda wr, rd, wait, stall, r=t1.r0, rb=t0.r0: isa.encode_mufu(r, rb, op=isa.MUFU_EX2, wr=wr, stall=stall, wait=wait), reads=(t0.r0,), writes=(t1.r0,), var_lat=True))
            self.emit(Op(lambda wr, rd, wait, stall, r=t2.r0, ra=t1.r0: isa.encode_fadd_i(r, ra, 1.0, stall=stall, wait=wait), reads=(t1.r0,), writes=(t2.r0,)))
            self.emit(Op(lambda wr, rd, wait, stall, r=t3.r0, rb=t2.r0: isa.encode_mufu(r, rb, op=isa.MUFU_RCP, wr=wr, stall=stall, wait=wait), reads=(t2.r0,), writes=(t3.r0,), var_lat=True))
            self.emit(Op(lambda wr, rd, wait, stall, r=d.r0, ra=x.r0, rb=t3.r0: isa.encode_fmul_r(r, ra, rb, stall=stall, wait=wait), reads=(x.r0, t3.r0), writes=(d.r0,)))
            return d
        if name == "u32_to_f32":
            a, d = self.eval_expr(args[0]), self.dst_for("f32", hint_dst)
            self.emit(Op(lambda wr, rd, wait, stall, r=d.r0, rb=a.r0: isa.encode_i2fp_u32(r, rb, stall=stall, wait=wait), reads=(a.r0,), writes=(d.r0,)))
            return d
        if name in ("u32_as_f32", "f32_as_u32"):
            return Val("f32" if name == "u32_as_f32" else "u32", self.eval_expr(args[0], hint_dst=hint_dst).regs)
        if name in ("bf16_lo", "bf16_to_f32"):
            a, d = self.eval_expr(args[0]), self.dst_for("f32", hint_dst)
            self.emit(Op(lambda wr, rd, wait, stall, r=d.r0, ra=a.r0: isa.encode_shf_l_i(r, ra, 16, stall=stall, wait=wait), reads=(a.r0,), writes=(d.r0,)))
            return d
        if name == "bf16_hi":
            a, d = self.eval_expr(args[0]), self.dst_for("f32", hint_dst)
            self.emit(Op(lambda wr, rd, wait, stall, r=d.r0, ra=a.r0: isa.encode_lop3_i(r, ra, 0xFFFF0000, lut=0xC0, stall=stall, wait=wait), reads=(a.r0,), writes=(d.r0,), pipe="lop3"))
            return d
        if name == "f32_to_bf16":
            a, d = self.eval_expr(args[0]), self.dst_for("u32", hint_dst, any_scalar=True)
            self.emit(Op(lambda wr, rd, wait, stall, r=d.r0, rlo=a.r0: isa.encode_f2fp_bf16_pack(r, isa.RZ, rlo, stall=stall, wait=wait), reads=(a.r0,), writes=(d.r0,)))
            return d
        if name in ("pack_bf16x2", "cvt_f32x2_e4m3x2", "pack_u16x2"):
            lo, hi, d = self.eval_expr(args[0]), self.eval_expr(args[1]), self.dst_for("u32", hint_dst, any_scalar=True)
            if name == "pack_u16x2":
                self.emit(Op(lambda wr, rd, wait, stall, r=d.r0, a=lo.r0, c=hi.r0: isa.encode_prmt_i(r, a, 0x5410, c, stall=stall, wait=wait), reads=(lo.r0, hi.r0), writes=(d.r0,)))
            else:
                fn = isa.encode_f2fp_bf16_pack if name == "pack_bf16x2" else isa.encode_f2fp_e4m3_pack
                self.emit(Op(lambda wr, rd, wait, stall, r=d.r0, rhi=hi.r0, rlo=lo.r0, enc=fn: enc(r, rhi, rlo, stall=stall, wait=wait), reads=(hi.r0, lo.r0), writes=(d.r0,)))
            return d
        if name == "cvt_e2m1x2_f32x2":
            b, d, fp16x2 = self.eval_expr(args[0]), self.dst_for("f32x2", hint_dst), self.alloc_val("u32", temp=True)
            self.emit(Op(lambda wr, rd, wait, stall, r=fp16x2.r0, rb=b.r0: isa.encode_f2fp_e2m1_unpack(r, rb, stall=stall, wait=wait), reads=(b.r0,), writes=(fp16x2.r0,)))
            self.emit(Op(lambda wr, rd, wait, stall, r=d.regs[0], rb=fp16x2.r0: isa.encode_hadd2_f32_half(r, rb, hi_half=False, stall=stall, wait=wait), reads=(fp16x2.r0,), writes=(d.regs[0],), pipe="fp32"))
            self.emit(Op(lambda wr, rd, wait, stall, r=d.regs[1], rb=fp16x2.r0: isa.encode_hadd2_f32_half(r, rb, hi_half=True, stall=stall, wait=wait), reads=(fp16x2.r0,), writes=(d.regs[1],), pipe="fp32"))
            return d
        if name == "cvt_e2m1x4_f32x4":
            w, sh, d = self.eval_expr(args[0]), self._const_int(args[1], "cvt_e2m1x4_f32x4 shift"), self.dst_for("f32x4", hint_dst)
            h0, h1 = self.alloc_val("u32", temp=True), self.alloc_val("u32", temp=True)
            if sh == 0:
                b1 = self.alloc_val("u32", temp=True)
                self.emit(Op(lambda wr, rd, wait, stall, r=b1.r0, c=w.r0: isa.encode_shf_r_u32_hi_i(r, 8, c, stall=stall, wait=wait), reads=(w.r0,), writes=(b1.r0,)))
                self.emit(Op(lambda wr, rd, wait, stall, r=h0.r0, rb=w.r0: isa.encode_f2fp_e2m1_unpack(r, rb, stall=stall, wait=wait), reads=(w.r0,), writes=(h0.r0,)))
                self.emit(Op(lambda wr, rd, wait, stall, r=h1.r0, rb=b1.r0: isa.encode_f2fp_e2m1_unpack(r, rb, stall=stall, wait=wait), reads=(b1.r0,), writes=(h1.r0,)))
            else:
                b0, b1 = self.alloc_val("u32", temp=True), self.alloc_val("u32", temp=True)
                self.emit(Op(lambda wr, rd, wait, stall, r=b0.r0, s=sh, c=w.r0: isa.encode_shf_r_u32_hi_i(r, s, c, stall=stall, wait=wait), reads=(w.r0,), writes=(b0.r0,)))
                self.emit(Op(lambda wr, rd, wait, stall, r=b1.r0, s=sh + 8, c=w.r0: isa.encode_shf_r_u32_hi_i(r, s, c, stall=stall, wait=wait), reads=(w.r0,), writes=(b1.r0,)))
                self.emit(Op(lambda wr, rd, wait, stall, r=h0.r0, rb=b0.r0: isa.encode_f2fp_e2m1_unpack(r, rb, stall=stall, wait=wait), reads=(b0.r0,), writes=(h0.r0,)))
                self.emit(Op(lambda wr, rd, wait, stall, r=h1.r0, rb=b1.r0: isa.encode_f2fp_e2m1_unpack(r, rb, stall=stall, wait=wait), reads=(b1.r0,), writes=(h1.r0,)))
            self._emit_hadd2_quad(d, h0, h1)
            return d
        if name == "cvt_e4m3x4_f32x4":
            w, d = self.eval_expr(args[0]), self.dst_for("f32x4", hint_dst)
            h0, h1 = self.alloc_val("u32", temp=True), self.alloc_val("u32", temp=True)
            self.emit(Op(lambda wr, rd, wait, stall, r=h0.r0, rb=w.r0: isa.encode_f2fp_e4m3_unpack(r, rb, hi_half=False, stall=stall, wait=wait), reads=(w.r0,), writes=(h0.r0,)))
            self.emit(Op(lambda wr, rd, wait, stall, r=h1.r0, rb=w.r0: isa.encode_f2fp_e4m3_unpack(r, rb, hi_half=True, stall=stall, wait=wait), reads=(w.r0,), writes=(h1.r0,)))
            self._emit_hadd2_quad(d, h0, h1)
            return d
        if name == "e4m3_to_f32":
            b, d = self.eval_expr(args[0]), self.dst_for("f32", hint_dst)
            sign, absb, exp, mant, sub_s = (self.alloc_val(t, temp=True) for t in ("u32", "u32", "u32", "u32", "f32"))
            self.emit(Op(lambda wr, rd, wait, stall, r=sign.r0, a=b.r0: isa.encode_lop3_i(r, a, 0x80, lut=0xC0, stall=stall, wait=wait), reads=(b.r0,), writes=(sign.r0,)))
            self.emit(Op(lambda wr, rd, wait, stall, r=sign.r0, a=sign.r0: isa.encode_shf_l_i(r, a, 24, stall=stall, wait=wait), reads=(sign.r0,), writes=(sign.r0,)))
            self.emit(Op(lambda wr, rd, wait, stall, r=absb.r0, a=b.r0: isa.encode_lop3_i(r, a, 0x7F, lut=0xC0, stall=stall, wait=wait), reads=(b.r0,), writes=(absb.r0,)))
            self.emit(Op(lambda wr, rd, wait, stall, r=exp.r0, c=absb.r0: isa.encode_shf_r_u32_hi_i(r, 3, c, stall=stall, wait=wait), reads=(absb.r0,), writes=(exp.r0,)))
            self.emit(Op(lambda wr, rd, wait, stall, r=mant.r0, a=absb.r0: isa.encode_lop3_i(r, a, 0x07, lut=0xC0, stall=stall, wait=wait), reads=(absb.r0,), writes=(mant.r0,)))
            self.emit(Op(lambda wr, rd, wait, stall, r=sub_s.r0, rb=mant.r0: isa.encode_i2fp_u32(r, rb, stall=stall, wait=wait), reads=(mant.r0,), writes=(sub_s.r0,)))
            self.emit(Op(lambda wr, rd, wait, stall, r=sub_s.r0, ra=sub_s.r0: isa.encode_fmul_i(r, ra, 1.0 / 512.0, stall=stall, wait=wait), reads=(sub_s.r0,), writes=(sub_s.r0,)))
            self.emit(Op(lambda wr, rd, wait, stall, a=exp.r0: isa.encode_isetp_i(2, a, 0, cmp_op=isa.CMP_NE, unsigned=True, stall=stall, wait=wait), reads=(exp.r0,), pwrites=(2,)))
            self.emit(Op(lambda wr, rd, wait, stall, r=exp.r0, a=exp.r0: isa.encode_iadd3_i(r, a, 120, stall=stall, wait=wait), reads=(exp.r0,), writes=(exp.r0,)))
            self.emit(Op(lambda wr, rd, wait, stall, r=exp.r0, a=exp.r0: isa.encode_shf_l_i(r, a, 23, stall=stall, wait=wait), reads=(exp.r0,), writes=(exp.r0,)))
            self.emit(Op(lambda wr, rd, wait, stall, r=mant.r0, a=mant.r0: isa.encode_shf_l_i(r, a, 20, stall=stall, wait=wait), reads=(mant.r0,), writes=(mant.r0,)))
            self.emit(Op(lambda wr, rd, wait, stall, r=exp.r0, a=exp.r0, c=mant.r0: isa.encode_lop3_r(r, a, c, lut=0xFC, stall=stall, wait=wait), reads=(exp.r0, mant.r0), writes=(exp.r0,)))
            self.emit(Op(lambda wr, rd, wait, stall, r=exp.r0, a=exp.r0, c=sub_s.r0: isa.encode_sel_r(r, a, c, 2, stall=stall, wait=wait), reads=(exp.r0, sub_s.r0), preads=(2,), writes=(exp.r0,)))
            self.emit(Op(lambda wr, rd, wait, stall, a=absb.r0: isa.encode_isetp_i(2, a, 0x7F, cmp_op=isa.CMP_EQ, unsigned=True, stall=stall, wait=wait), reads=(absb.r0,), pwrites=(2,)))
            self.emit(Op(lambda wr, rd, wait, stall, r=exp.r0, a=exp.r0: isa.encode_sel_i(r, a, 0x7FC00000, 2, neg_sp=True, stall=stall, wait=wait), reads=(exp.r0,), preads=(2,), writes=(exp.r0,)))
            self.emit(Op(lambda wr, rd, wait, stall, r=d.r0, a=exp.r0, c=sign.r0: isa.encode_lop3_r(r, a, c, lut=0xFC, stall=stall, wait=wait), reads=(exp.r0, sign.r0), writes=(d.r0,)))
            return d
        if name == "ue4m3_to_f32":
            b, d = self.eval_expr(args[0]), self.dst_for("f32", hint_dst)
            exp, mant, e_adj, e_sh, m_sh, norm_bits, sub_f, sub_s = (self.alloc_val(t, temp=True) for t in ("u32", "u32", "u32", "u32", "u32", "u32", "f32", "f32"))
            self.emit(Op(lambda wr, rd, wait, stall, r=exp.r0, c=b.r0: isa.encode_shf_r_u32_hi_i(r, 3, c, stall=stall, wait=wait), reads=(b.r0,), writes=(exp.r0,)))
            self.emit(Op(lambda wr, rd, wait, stall, r=exp.r0, a=exp.r0: isa.encode_lop3_i(r, a, 0x0F, lut=0xC0, stall=stall, wait=wait), reads=(exp.r0,), writes=(exp.r0,)))
            self.emit(Op(lambda wr, rd, wait, stall, r=mant.r0, a=b.r0: isa.encode_lop3_i(r, a, 0x07, lut=0xC0, stall=stall, wait=wait), reads=(b.r0,), writes=(mant.r0,)))
            self.emit(Op(lambda wr, rd, wait, stall, r=e_adj.r0, a=exp.r0: isa.encode_iadd3_i(r, a, 120, stall=stall, wait=wait), reads=(exp.r0,), writes=(e_adj.r0,)))
            self.emit(Op(lambda wr, rd, wait, stall, r=e_sh.r0, a=e_adj.r0: isa.encode_shf_l_i(r, a, 23, stall=stall, wait=wait), reads=(e_adj.r0,), writes=(e_sh.r0,)))
            self.emit(Op(lambda wr, rd, wait, stall, r=m_sh.r0, a=mant.r0: isa.encode_shf_l_i(r, a, 20, stall=stall, wait=wait), reads=(mant.r0,), writes=(m_sh.r0,)))
            self.emit(Op(lambda wr, rd, wait, stall, r=norm_bits.r0, a=e_sh.r0, c=m_sh.r0: isa.encode_lop3_r(r, a, c, lut=0xFC, stall=stall, wait=wait), reads=(e_sh.r0, m_sh.r0), writes=(norm_bits.r0,)))
            self.emit(Op(lambda wr, rd, wait, stall, r=sub_f.r0, rb=mant.r0: isa.encode_i2fp_u32(r, rb, stall=stall, wait=wait), reads=(mant.r0,), writes=(sub_f.r0,)))
            self.emit(Op(lambda wr, rd, wait, stall, r=sub_s.r0, ra=sub_f.r0: isa.encode_fmul_i(r, ra, 1.0 / 512.0, stall=stall, wait=wait), reads=(sub_f.r0,), writes=(sub_s.r0,)))
            self.emit(Op(lambda wr, rd, wait, stall, a=exp.r0: isa.encode_isetp_i(2, a, 0, cmp_op=isa.CMP_NE, unsigned=True, stall=stall, wait=wait), reads=(exp.r0,), pwrites=(2,)))
            self.emit(Op(lambda wr, rd, wait, stall, r=d.r0, a=norm_bits.r0, c=sub_s.r0: isa.encode_sel_r(r, a, c, 2, stall=stall, wait=wait), reads=(norm_bits.r0, sub_s.r0), preads=(2,), writes=(d.r0,)))
            return d
        if name == "ue8m0_to_f32":
            b, d = self.eval_expr(args[0]), self.dst_for("f32", hint_dst)
            eb, sh, t1 = (self.alloc_val("u32", temp=True) for _ in range(3))
            self.emit(Op(lambda wr, rd, wait, stall, r=eb.r0, a=b.r0: isa.encode_lop3_i(r, a, 0xFF, lut=0xC0, stall=stall, wait=wait), reads=(b.r0,), writes=(eb.r0,)))
            self.emit(Op(lambda wr, rd, wait, stall, r=sh.r0, a=eb.r0: isa.encode_shf_l_i(r, a, 23, stall=stall, wait=wait), reads=(eb.r0,), writes=(sh.r0,)))
            self.emit(Op(lambda wr, rd, wait, stall, a=eb.r0: isa.encode_isetp_i(2, a, 0, cmp_op=isa.CMP_EQ, unsigned=True, stall=stall, wait=wait), reads=(eb.r0,), pwrites=(2,)))
            self.emit(Op(lambda wr, rd, wait, stall, r=t1.r0, a=sh.r0: isa.encode_sel_i(r, a, 0x00400000, 2, neg_sp=True, stall=stall, wait=wait), reads=(sh.r0,), preads=(2,), writes=(t1.r0,)))
            self.emit(Op(lambda wr, rd, wait, stall, a=eb.r0: isa.encode_isetp_i(2, a, 255, cmp_op=isa.CMP_EQ, unsigned=True, stall=stall, wait=wait), reads=(eb.r0,), pwrites=(2,)))
            self.emit(Op(lambda wr, rd, wait, stall, r=d.r0, a=t1.r0: isa.encode_sel_i(r, a, 0, 2, neg_sp=True, stall=stall, wait=wait), reads=(t1.r0,), preads=(2,), writes=(d.r0,)))
            return d
        if name == "pow2_ceil_e8m0_bits":
            amax, d = self.eval_expr(args[0]), self.dst_for("u32", hint_dst, any_scalar=True)
            sc, b_add, exp, cl = (self.alloc_val(t, temp=True) for t in ("f32", "u32", "u32", "u32"))
            self.emit(Op(lambda wr, rd, wait, stall, r=sc.r0, ra=amax.r0: isa.encode_fmul_i(r, ra, 1.0 / 448.0, stall=stall, wait=wait), reads=(amax.r0,), writes=(sc.r0,)))
            self.emit(Op(lambda wr, rd, wait, stall, r=b_add.r0, ra=sc.r0: isa.encode_iadd3_i(r, ra, 0x007FFFFF, stall=stall, wait=wait), reads=(sc.r0,), writes=(b_add.r0,)))
            self.emit(Op(lambda wr, rd, wait, stall, r=exp.r0, c=b_add.r0: isa.encode_shf_r_u32_hi_i(r, 23, c, stall=stall, wait=wait), reads=(b_add.r0,), writes=(exp.r0,)))
            self.emit(Op(lambda wr, rd, wait, stall, a=exp.r0: isa.encode_isetp_i(2, a, 254, cmp_op=isa.CMP_GT, unsigned=True, stall=stall, wait=wait), reads=(exp.r0,), pwrites=(2,)))
            self.emit(Op(lambda wr, rd, wait, stall, r=cl.r0, a=exp.r0: isa.encode_sel_i(r, a, 254, 2, neg_sp=True, stall=stall, wait=wait), reads=(exp.r0,), preads=(2,), writes=(cl.r0,)))
            self.emit(Op(lambda wr, rd, wait, stall, a=amax.r0: isa.encode_fsetp_i(2, a, 0.0, cmp_op=isa.CMP_GT, stall=stall, wait=wait), reads=(amax.r0,), pwrites=(2,)))
            self.emit(Op(lambda wr, rd, wait, stall, r=d.r0, a=cl.r0: isa.encode_sel_i(r, a, 0, 2, neg_sp=False, stall=stall, wait=wait), reads=(cl.r0,), preads=(2,), writes=(d.r0,)))
            return d
        if name in PACK_TYPES:
            vals = [self.eval_expr(a) for a in args]
            return self._emit_pack(PACK_TYPES[name], tuple(v.r0 for v in vals), hint_dst)
        if name in SHFL_ENC:
            v, arg1, enc = self.eval_expr(args[0]), self._const_int(args[1], f"{name} lane arg"), SHFL_ENC[name]
            d = self.dst_for(v.vtype, hint_dst)
            self.emit(Op(lambda wr, rd, wait, stall, r=d.r0, a=v.r0, m=arg1, fn=enc: fn(r, a, m, wr=wr, stall=stall, wait=wait), reads=(v.r0,), writes=(d.r0,), var_lat=True))
            return d
        if name == "shfl_idx":
            v, lane_c = self.eval_expr(args[0]), try_eval_const(args[1], self.consts)
            d = self.dst_for(v.vtype, hint_dst)
            if lane_c is not None and int(lane_c) == 0:
                self.emit(Op(lambda wr, rd, wait, stall: isa.encode_warpsync_all(stall=stall, wait=wait), is_bar=True))
                self.emit(Op(lambda wr, rd, wait, stall, r=d.r0, a=v.r0: isa.encode_shfl_idx(r, a, isa.RZ, wr=wr, stall=stall, wait=wait), reads=(v.r0,), writes=(d.r0,), var_lat=True))
            else:
                lv = self.eval_expr(args[1])
                self.emit(Op(lambda wr, rd, wait, stall: isa.encode_warpsync_all(stall=stall, wait=wait), is_bar=True))
                self.emit(Op(lambda wr, rd, wait, stall, r=d.r0, a=v.r0, l=lv.r0: isa.encode_shfl_idx(r, a, l, wr=wr, stall=stall, wait=wait), reads=(v.r0, lv.r0), writes=(d.r0,), var_lat=True))
            return d
        if name in ("warp_sum", "warp_max", "oct_sum", "oct_max", "quad_max", "quad_sum"):
            d = self.dst_for("f32", hint_dst)
            v = self.eval_expr(args[0], hint_dst=d)
            if d.r0 != v.r0:
                self.emit(Op(lambda wr, rd, wait, stall, r=d.r0, s=v.r0: isa.encode_mov_r(r, s, stall=stall, wait=wait), reads=(v.r0,), writes=(d.r0,)))
            tmp = self.alloc_val("f32", temp=True)
            masks = (16, 8, 4, 2, 1) if name.startswith("warp_") else ((4, 2, 1) if name.startswith("oct_") else (2, 1))
            is_max = name.endswith("_max")
            for m in masks:
                self.emit(Op(lambda wr, rd, wait, stall, r=tmp.r0, a=d.r0, mk=m: isa.encode_shfl_bfly(r, a, mk, wr=wr, stall=stall, wait=wait), reads=(d.r0,), writes=(tmp.r0,), var_lat=True))
                if is_max:
                    self.emit(Op(lambda wr, rd, wait, stall, r=d.r0, a=d.r0, b=tmp.r0: isa.encode_fmnmx_r(r, a, b, is_max=True, stall=stall, wait=wait), reads=(d.r0, tmp.r0), writes=(d.r0,)))
                else:
                    self.emit(Op(lambda wr, rd, wait, stall, r=d.r0, a=d.r0, b=tmp.r0: isa.encode_fadd_r(r, a, b, stall=stall, wait=wait), reads=(d.r0, tmp.r0), writes=(d.r0,), pipe="fp32"))
            return d
        raise self._err("E_INTRINSIC", f"unknown intrinsic {name!r}")

    def list_schedule_block(self, block):
        n = len(block)
        if n <= 2: return block
        succ, indeg = [{} for _ in range(n)], [0] * n
        for i in range(n):
            oi = block[i]
            for j in range(i + 1, n):
                oj, lat = block[j], 0
                if (oi.writes & oj.reads) or (oi.uwrites & oj.ureads):
                    if oi.var_lat: lat = 20 if oi.mem_addr_reads else 14
                    elif oi.pipe == "fp32" and oj.pipe == "fp32": lat = 4
                    elif oj.mem_addr_reads & oi.writes: lat = oi.fixed_lat + 1
                    elif oj.pipe == "mma" and oi.pipe != "mma": lat = oi.fixed_lat + 3
                    else: lat = oi.fixed_lat
                if oi.pwrites & oj.preads: lat = max(lat, 13)
                if (oi.reads & oj.writes) or (oi.ureads & oj.uwrites) or (oi.preads & oj.pwrites):
                    lat = max(lat, 6 if ((oi.mem_addr_reads & oj.writes) or (oi.var_lat and (oi.reads & oj.writes))) else 1)
                if (oi.writes & oj.writes) or (oi.uwrites & oj.uwrites) or (oi.pwrites & oj.pwrites): lat = max(lat, 1)
                if (oi.is_store and (oj.is_store or oj.var_lat)) or (oi.var_lat and oj.is_store): lat = max(lat, 1)
                if oi.forced_wr is not None and oj.forced_wr is not None and oi.forced_wr != oj.forced_wr: lat = max(lat, 1)
                if lat > 0:
                    succ[i][j] = lat
                    indeg[j] += 1
        height = [1] * n
        for i in range(n - 1, -1, -1):
            height[i] = max((lat + height[j] for j, lat in succ[i].items()), default=1)
        ready, earliest, cur_cycle, out = [i for i in range(n) if indeg[i] == 0], [0] * n, 0, []
        while ready:
            best_pos = min(range(len(ready)), key=lambda pos: (max(0, earliest[ready[pos]] - cur_cycle), 0 if (block[ready[pos]].var_lat and not block[ready[pos]].is_store) else 1, -height[ready[pos]], ready[pos]))
            chosen = ready.pop(best_pos)
            out.append(block[chosen])
            issue_cyc = max(cur_cycle, earliest[chosen])
            for j, lat in succ[chosen].items():
                if issue_cyc + lat > earliest[j]: earliest[j] = issue_cyc + lat
                indeg[j] -= 1
                if indeg[j] == 0: ready.append(j)
            cur_cycle = issue_cyc + 1
        return out

    def reorder_ops(self):
        out, block = [], []
        for op in self.ops:
            if op.label is not None or op.is_branch or op.is_exit or op.is_bar or op.forced_wait != 0:
                if block:
                    out.extend(self.list_schedule_block(block))
                    block = []
                out.append(op)
            else:
                block.append(op)
        if block: out.extend(self.list_schedule_block(block))
        self.ops = out

    def schedule_and_encode(self):
        self.reorder_ops()
        real_ops, reg_bar, ureg_bar, rd_bar, bar_batch, bar_count = [], {}, {}, {}, {}, [0] * 6
        has_forced = any(op.forced_wr is not None and op.forced_wr >= 4 for op in self.ops)
        reserve_sb0 = any(op.forced_wr == 0 for op in self.ops)
        dyn_bars = 4 if has_forced else 6
        rd_slot, wr_bars, min_wr, bar_cap = dyn_bars - 1, dyn_bars - 1, 1 if reserve_sb0 else 0, 28
        next_bar = min_wr

        def clear_bars(mask):
            nonlocal reg_bar, ureg_bar, rd_bar
            reg_bar = {k: v for k, v in reg_bar.items() if not (mask & (1 << v))}
            ureg_bar = {k: v for k, v in ureg_bar.items() if not (mask & (1 << v))}
            rd_bar = {k: (v & ~mask) for k, v in rd_bar.items() if (v & ~mask)}
            for b in range(6):
                if mask & (1 << b):
                    bar_batch.pop(b, None)
                    bar_count[b] = 0

        for op in self.ops:
            all_b = set(reg_bar.values()) | set(ureg_bar.values()) | {b for m in rd_bar.values() for b in range(6) if m & (1 << b)}
            if op.label is not None:
                pending_dyn = sum(1 << b for b in all_b if not has_forced or b < 4)
                if pending_dyn:
                    prev = real_ops[-1] if real_ops else None
                    if prev is not None and prev.label is None and not prev.preads and not prev.var_lat and not prev.mem_addr_reads and not prev.is_branch:
                        prev.wait |= pending_dyn
                    else:
                        nop = Op(lambda wr, rd, wait, stall: isa.encode_nop(stall=stall, wait=wait), forced_wait=pending_dyn)
                        nop.wait = pending_dyn
                        real_ops.append(nop)
                clear_bars(0x0F if has_forced else 0x3F)
                real_ops.append(op)
                continue
            wait_mask = op.forced_wait
            for r in op.reads | op.writes:
                if r in reg_bar: wait_mask |= 1 << reg_bar[r]
            for r in op.writes:
                if r in rd_bar: wait_mask |= rd_bar[r]
            for u in op.ureads | op.uwrites:
                if u in ureg_bar: wait_mask |= 1 << ureg_bar[u]
            if (op.is_bar and op.forced_wr != 0) or (op.is_exit and not op.preads):
                for b in all_b: wait_mask |= 1 << b
            elif op.is_branch:
                pending_b = sum(1 << b for b in all_b if not has_forced or b < 4)
                if not op.preads:
                    wait_mask |= pending_b
                elif pending_b:
                    nop = Op(lambda wr, rd, wait, stall: isa.encode_nop(stall=stall, wait=wait), forced_wait=pending_b)
                    nop.wait = pending_b
                    real_ops.append(nop)
                    clear_bars(pending_b)
            if op.var_lat:
                if op.forced_wr is not None:
                    b = op.forced_wr
                    if not (op.batch_id is not None and bar_batch.get(b) == op.batch_id) and b in all_b:
                        wait_mask |= 1 << b
                else:
                    b, span = None, wr_bars - min_wr
                    for step in range(span):
                        cand = min_wr + ((next_bar - min_wr + step) % span)
                        if bar_count[cand] == 0 and not (wait_mask & (1 << cand)):
                            b, next_bar = cand, min_wr + ((cand - min_wr + 1) % span)
                            break
                    if b is None:
                        for cand in range(wr_bars - 1, min_wr - 1, -1):
                            if bar_count[cand] < bar_cap and not (wait_mask & (1 << cand)):
                                b = cand
                                break
                    if b is None:
                        b, next_bar = next_bar, min_wr + ((next_bar - min_wr + 1) % span)
                        wait_mask |= 1 << b
                op.wr = b
            if op.mem_addr_reads:
                if bar_count[rd_slot] >= bar_cap and not (wait_mask & (1 << rd_slot)):
                    wait_mask |= 1 << rd_slot
                op.rd = rd_slot
            self_conflict = ((1 << op.wr) if op.var_lat and (wait_mask & (1 << op.wr)) else 0) | ((1 << op.rd) if op.mem_addr_reads and (wait_mask & (1 << op.rd)) else 0)
            if self_conflict:
                nop = Op(lambda wr, rd, wait, stall: isa.encode_nop(stall=stall, wait=wait), forced_wait=self_conflict)
                nop.wait = self_conflict
                real_ops.append(nop)
                wait_mask &= ~self_conflict
                clear_bars(self_conflict)
            op.wait = wait_mask
            if wait_mask and not op.preads: clear_bars(wait_mask)
            if op.var_lat:
                for r in op.writes: reg_bar[r] = op.wr
                for u in op.uwrites: ureg_bar[u] = op.wr
                if not op.mem_addr_reads:
                    for r in op.reads: rd_bar[r] = rd_bar.get(r, 0) | (1 << op.wr)
                bar_batch[op.wr] = op.batch_id
                bar_count[op.wr] += 1
            if op.mem_addr_reads:
                for r in op.mem_addr_reads: rd_bar[r] = rd_bar.get(r, 0) | (1 << op.rd)
                bar_count[op.rd] += 1
            real_ops.append(op)

        ready_r, war_ready_r, ready_ur, war_ready_ur, ready_p, bar_issue_cycle, cur_cycle, last_real, sched_ops = {}, {}, {}, {}, {}, {}, 0, None, []
        for op in real_ops:
            if op.label is not None:
                if last_real is not None and last_real.stall < 6: last_real.stall = 6
                ready_r.clear(); war_ready_r.clear(); ready_ur.clear(); war_ready_ur.clear(); ready_p.clear()
                cur_cycle += 6
                last_real = None
                sched_ops.append(op)
                continue
            need = cur_cycle
            for r in op.reads:
                if r in ready_r:
                    p_cyc, p_pipe, p_lat = ready_r[r]
                    extra = 3 if op.pipe == "int64" or (op.pipe == "mma" and p_pipe != "mma") else 0
                    need = max(need, p_cyc + (4 if p_pipe == "fp32" and op.pipe == "fp32" else p_lat + extra))
            for r in op.writes:
                if r in war_ready_r: need = max(need, war_ready_r[r])
            for r in op.mem_addr_reads:
                if r in ready_r: need = max(need, ready_r[r][0] + ready_r[r][2] + 1)
            for u in op.ureads:
                if u in ready_ur:
                    need = max(need, ready_ur[u][0] + ready_ur[u][1])
            for u in op.uwrites:
                if u in war_ready_ur:
                    need = max(need, war_ready_ur[u])
            for p in op.preads:
                if p in ready_p:
                    need = max(need, ready_p[p])
            if op.wait:
                for b in range(6):
                    if (op.wait & (1 << b)) and b in bar_issue_cycle: need = max(need, bar_issue_cycle[b] + 5)
            gap = need - cur_cycle
            if gap > 0 and last_real is not None:
                add = min(gap, 15 - last_real.stall)
                last_real.stall += add; cur_cycle += add; gap -= add
            while gap > 0:
                nop = Op(lambda wr, rd, wait, stall: isa.encode_nop(stall=stall, wait=wait))
                nop.stall = min(gap, 15); sched_ops.append(nop); cur_cycle += nop.stall; gap -= nop.stall
            op.stall = 5 if (op.is_exit or op.is_branch or op.is_bar) else 1
            for r in op.writes: ready_r[r] = (cur_cycle, op.pipe, op.fixed_lat)
            for u in op.uwrites: ready_ur[u] = (cur_cycle, op.fixed_lat)
            for r in op.mem_addr_reads: war_ready_r[r] = max(war_ready_r.get(r, 0), cur_cycle + 6)
            if op.var_lat or op.pipe == "mma":
                for r in op.reads: war_ready_r[r] = max(war_ready_r.get(r, 0), cur_cycle + (18 if op.pipe == "mma" else 6))
                for u in op.ureads: war_ready_ur[u] = max(war_ready_ur.get(u, 0), cur_cycle + 6)
            for p in op.pwrites: ready_p[p] = cur_cycle + 13
            if op.var_lat: bar_issue_cycle[op.wr] = cur_cycle
            if op.mem_addr_reads: bar_issue_cycle[op.rd] = cur_cycle
            cur_cycle += op.stall
            sched_ops.append(op)
            last_real = op

        label_pc, pc = {}, 0
        for op in sched_ops:
            if op.label is not None: label_pc[op.label] = pc
            else: pc += 16
        insns, pc = [], 0
        for op in sched_ops:
            if op.label is not None: continue
            insns.append(op.encoder(label_pc[op.target_label] - (pc + 16), op.wr, op.rd, op.wait, op.stall) if op.is_branch else op.encoder(op.wr, op.rd, op.wait, op.stall))
            pc += 16
        return insns


def compile_program(prog, strict_reg_budget=False):
    consts = prog["consts"]
    return [KernelCompiler(kdef, consts, strict_reg_budget=strict_reg_budget).compile() for kdef in prog["kernels"]]
