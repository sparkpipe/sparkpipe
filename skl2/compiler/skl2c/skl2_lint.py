import hashlib
import os
from skl2_frontend import Parser, Skl2CompileError, tokenize

MAX_CCN, MAX_NESTING, MAX_KERNEL_STMTS, DUP_WINDOW, REPO_DUP_WINDOW = 16, 4, 80, 8, 8
MODEL_PREFIXES = ("dsv41_", "k3_", "glm5next_", "glm52_", "ling_", "gemma4_", "hy4_", "mimo26_", "motif_")
STORE_CALLS = {
    "stg256", "stg256_sys", "stg128", "stg128_stream", "stg128_sys",
    "stg64", "stg64_sys", "stg64_gpu", "stg64_rel_sys", "stg64_rel_gpu",
    "stg32", "stg32_stream", "stg32_sys", "stg32_rel_sys", "stg16", "stg16_sys", "stg8", "stg8_sys",
    "atomg_add_u32", "atomg_max_u32", "atomg_exch_u32", "atomg_add_u64", "atomg_max_u64", "atomg_cas_u64",
}
PDL_WAIT_CALLS, PDL_RELEASE_CALLS = {"pdl_wait", "acqbulk"}, {"pdl_release", "preexit"}
MEM_CALL_PREFIXES = ("ldg", "lds", "stg", "sts", "dyn_lds", "dyn_sts", "atomg", "ldsm_", "cluster_lds32")
LOAD_CALL_PREFIXES = ("ldg", "lds", "dyn_lds", "atomg", "ldsm_", "cluster_lds32")
TERNARY_MEM_DEBT = {
    "skl2/kernels/collective.skl2": 12, "skl2/kernels/recurrent.skl2": 12, "skl2/kernels/attention.skl2": 8,
    "skl2/kernels/stage_mem.skl2": 7, "skl2/kernels/linear.skl2": 3, "skl2/kernels/moe_mma.skl2": 3,
    "skl2/kernels/moe_route.skl2": 3, "skl2/kernels/head.skl2": 3, "skl2/stdlib/mma.skl2": 2, "skl2/kernels/mma_gemm.skl2": 2,
}
MACRO_MULTI_EVAL_DEBT = {
    "skl2/kernels/moe_mma.skl2": 66, "skl2/kernels/collective.skl2": 47, "skl2/kernels/moe_route.skl2": 42,
    "skl2/kernels/norm_rope.skl2": 38, "skl2/kernels/head.skl2": 24, "skl2/kernels/attention.skl2": 22,
    "skl2/kernels/linear.skl2": 18, "skl2/kernels/hyperconn.skl2": 14, "skl2/kernels/route_quant.skl2": 13,
    "skl2/kernels/stage_mem.skl2": 9, "skl2/kernels/indexer.skl2": 5, "skl2/kernels/recurrent.skl2": 4,
    "skl2/stdlib/allreduce_ops.skl2": 2, "skl2/kernels/mma_gemm.skl2": 2,
}


def _sub_blocks(st):
    k = st[0]
    if k in ("if", "if_constexpr"): return (st[2], st[3])
    if k == "while": return (st[2],)
    if k == "unroll": return (st[4],)
    if k in ("for", "pipeline_for"): return (st[7],)
    return ()


def _count_stmts(stmts):
    return sum((0 if st[0] == "unroll" else 1) + sum(_count_stmts(b) for b in _sub_blocks(st)) for st in stmts)


def _expr_ccn(e):
    if not isinstance(e, tuple): return 0
    k = e[0]
    if k == "ternary": return 1 + _expr_ccn(e[1]) + _expr_ccn(e[2]) + _expr_ccn(e[3])
    if k == "bin": return (1 if e[1] in ("&&", "||") else 0) + _expr_ccn(e[2]) + _expr_ccn(e[3])
    if k == "call": return sum(_expr_ccn(a) for a in e[2])
    if k == "index": return _expr_ccn(e[1]) + _expr_ccn(e[2])
    if k in ("un", "field"): return _expr_ccn(e[2 if k == "un" else 1])
    return 0


def _ccn_and_depth(stmts, depth=0):
    ccn, max_d = 0, depth
    for st in stmts:
        k = st[0]
        if k == "if":
            c1, d1 = _ccn_and_depth(st[2], depth + 1)
            ccn += 1 + _expr_ccn(st[1]) + c1
            max_d = max(max_d, d1)
            if st[3]:
                ed = depth if (len(st[3]) == 1 and st[3][0][0] in ("if", "if_constexpr")) else depth + 1
                c2, d2 = _ccn_and_depth(st[3], ed)
                ccn += c2
                max_d = max(max_d, d2)
        elif k == "if_constexpr":
            c1, d1 = _ccn_and_depth(st[2], depth)
            c2, d2 = _ccn_and_depth(st[3], depth) if st[3] else (0, depth)
            ccn += c1 + c2
            max_d = max(max_d, d1, d2)
        elif k in ("for", "pipeline_for"):
            c1, d1 = _ccn_and_depth(st[7], depth + 1)
            ccn += 1 + _expr_ccn(st[5]) + c1
            max_d = max(max_d, d1)
        elif k == "while":
            c1, d1 = _ccn_and_depth(st[2], depth + 1)
            ccn += 1 + _expr_ccn(st[1]) + c1
            max_d = max(max_d, d1)
        elif k == "unroll":
            c1, d1 = _ccn_and_depth(st[4], depth)
            ccn += c1
            max_d = max(max_d, d1)
        elif k == "decl" and st[4] is not None: ccn += _expr_ccn(st[4])
        elif k == "assign": ccn += _expr_ccn(st[2]) + _expr_ccn(st[3])
        elif k == "expr": ccn += _expr_ccn(st[1])
    return ccn, max_d


def _norm_expr(e, vmap, norm_consts=False):
    if not isinstance(e, tuple): return repr(e)
    k = e[0]
    if k in ("int", "float", "str"): return f"#{k[0].upper()}" if norm_consts else f"{k}:{e[1]}"
    if k == "ident": return vmap.setdefault(e[1], f"${len(vmap)}")
    if k == "un": return f"({e[1]}{_norm_expr(e[2], vmap, norm_consts)})"
    if k == "bin": return f"({_norm_expr(e[2], vmap, norm_consts)}{e[1]}{_norm_expr(e[3], vmap, norm_consts)})"
    if k == "ternary": return f"({_norm_expr(e[1], vmap, norm_consts)}?{_norm_expr(e[2], vmap, norm_consts)}:{_norm_expr(e[3], vmap, norm_consts)})"
    if k == "call": return f"{e[1]}({','.join(_norm_expr(a, vmap, norm_consts) for a in e[2])})"
    if k == "index": return f"{_norm_expr(e[1], vmap, norm_consts)}[{_norm_expr(e[2], vmap, norm_consts)}]"
    if k == "field": return f"{_norm_expr(e[1], vmap, norm_consts)}.{e[2]}"
    return repr(e)


def _norm_stmt(st, vmap, norm_consts=False):
    k = st[0]
    if k == "shared": return f"shared {st[1]} {vmap.setdefault(st[2], f'${len(vmap)}')}[{_norm_expr(st[3], vmap, norm_consts)}]"
    if k == "reg_array": return f"{st[1]} {st[2]} {vmap.setdefault(st[3], f'${len(vmap)}')}[{_norm_expr(st[4], vmap, norm_consts)}]"
    if k == "decl":
        init = _norm_expr(st[4], vmap, norm_consts) if st[4] is not None else ""
        return f"{st[1]} {st[2]} {vmap.setdefault(st[3], f'${len(vmap)}')}={init}"
    if k == "return": return "ret"
    if k == "break": return "brk"
    if k == "while": return f"while({_norm_expr(st[1], vmap, norm_consts)}){{{';'.join(_norm_stmt(x, vmap, norm_consts) for x in st[2])}}}"
    if k == "assign": return f"{_norm_expr(st[2], vmap, norm_consts)}{st[1]}{_norm_expr(st[3], vmap, norm_consts)}"
    if k == "expr": return _norm_expr(st[1], vmap, norm_consts)
    if k in ("if", "if_constexpr"):
        return f"{k}({_norm_expr(st[1], vmap, norm_consts)}){{{';'.join(_norm_stmt(x, vmap, norm_consts) for x in st[2])}}}else{{{';'.join(_norm_stmt(x, vmap, norm_consts) for x in st[3])}}}"
    if k == "unroll":
        v = vmap.setdefault(st[1], f"${len(vmap)}")
        return f"unroll({v}={_norm_expr(st[2], vmap, norm_consts)}..{_norm_expr(st[3], vmap, norm_consts)}){{{';'.join(_norm_stmt(x, vmap, norm_consts) for x in st[4])}}}"
    if k in ("for", "pipeline_for"):
        v = vmap.setdefault(st[3], f"${len(vmap)}")
        return f"{k}({st[2]} {v}={_norm_expr(st[4], vmap, norm_consts)};{_norm_expr(st[5], vmap, norm_consts)};{_norm_stmt(st[6], vmap, norm_consts)}){{{';'.join(_norm_stmt(x, vmap, norm_consts) for x in st[7])}}}"
    return repr(st)


def _flat_stmts(stmts):
    out = []
    for st in stmts:
        out.append(st)
        for b in _sub_blocks(st): out.extend(_flat_stmts(b))
    return out


def _check_dup_subtrees(items, window=DUP_WINDOW, norm_consts=False):
    seen = {}
    for owner, file, stmts in items:
        flat = _flat_stmts(stmts)
        for i in range(max(0, len(flat) - window + 1)):
            win, vmap = flat[i:i + window], {}
            digest = hashlib.sha256("\n".join(_norm_stmt(s, vmap, norm_consts) for s in win).encode("utf-8")).hexdigest()[:16]
            if digest in seen:
                po, pf, pl, pi = seen[digest]
                if po != owner or abs(i - pi) >= window:
                    raise Skl2CompileError("E_DUP_SUBTREE", f"duplicated {window}-statement subtree in {owner} matches {po} at {pf}:{pl}; extract a macro or template", file, win[0][-1])
            else:
                seen[digest] = (owner, file, win[0][-1], i)


def audit_repo(root_dir, window=REPO_DUP_WINDOW):
    paths, items, total_lines, model_files = [], [], 0, []
    for dirpath, _, fnames in os.walk(root_dir):
        for fn in sorted(fnames):
            if fn.endswith(".skl2"): paths.append(os.path.join(dirpath, fn))
    paths.sort()
    for p in paths:
        txt = open(p, "r", encoding="utf-8").read()
        total_lines += txt.count("\n") + (1 if txt and not txt.endswith("\n") else 0)
        rel = os.path.relpath(p, root_dir)
        if os.path.basename(p).startswith(MODEL_PREFIXES): model_files.append(rel)
        u = Parser(tokenize(txt, p), p).parse_file()
        for mname, m in u["macros"].items(): items.append((f"macro {mname}", rel, m["body"]))
        for k in list(u["templates"].values()) + list(u["kernels"]): items.append((f"kernel {k['name']}", rel, k["body"]))
    seen, dup_total, dup_cross, dup_pairs = {}, 0, 0, {}
    for owner, rel, body in items:
        flat = _flat_stmts(body)
        for i in range(max(0, len(flat) - window + 1)):
            win, vmap = flat[i:i + window], {}
            d = hashlib.sha256("\n".join(_norm_stmt(s, vmap, True) for s in win).encode("utf-8")).hexdigest()[:16]
            if d in seen:
                po, pf, pi = seen[d]
                if po != owner or abs(i - pi) >= window:
                    dup_total += 1
                    if pf != rel: dup_cross += 1
                    pair = f"{min(pf, rel)} <-> {max(pf, rel)}"
                    dup_pairs[pair] = dup_pairs.get(pair, 0) + 1
            else:
                seen[d] = (owner, rel, i)
    return {"files": len(paths), "total_lines": total_lines, "dup_total": dup_total, "dup_cross": dup_cross, "model_files": sorted(model_files), "top_dup_pairs": sorted(dup_pairs.items(), key=lambda kv: -kv[1])[:12]}


def _walk_expr(e, refs=None, calls=None):
    if not isinstance(e, tuple): return
    k = e[0]
    if k == "ident" and refs is not None: (refs.append if isinstance(refs, list) else refs.add)(e[1])
    elif k == "call":
        if calls is not None: (calls.append if isinstance(calls, list) else calls.add)(e[1])
        for a in e[2]: _walk_expr(a, refs, calls)
    elif k in ("un", "field"): _walk_expr(e[2 if k == "un" else 1], refs, calls)
    elif k in ("bin", "index"): _walk_expr(e[2 if k == "bin" else 1], refs, calls); _walk_expr(e[3 if k == "bin" else 2], refs, calls)
    elif k == "ternary":
        for a in e[1:4]: _walk_expr(a, refs, calls)


def _collect_refs_and_calls(stmts, refs, calls):
    for st in stmts:
        k = st[0]
        if k in ("shared", "reg_array"): _walk_expr(st[3 if k == "shared" else 4], refs, calls)
        elif k == "decl" and st[4] is not None: _walk_expr(st[4], refs, calls)
        elif k == "assign":
            if st[1] != "=" or st[2][0] != "ident": _walk_expr(st[2], refs, calls)
            _walk_expr(st[3], refs, calls)
        elif k == "expr": _walk_expr(st[1], refs, calls)
        elif k in ("if", "if_constexpr"):
            _walk_expr(st[1], refs, calls); _collect_refs_and_calls(st[2], refs, calls); _collect_refs_and_calls(st[3], refs, calls)
        elif k == "while":
            _walk_expr(st[1], refs, calls); _collect_refs_and_calls(st[2], refs, calls)
        elif k == "unroll":
            _walk_expr(st[2], refs, calls); _walk_expr(st[3], refs, calls); _collect_refs_and_calls(st[4], refs, calls)
        elif k in ("for", "pipeline_for"):
            _walk_expr(st[4], refs, calls); _walk_expr(st[5], refs, calls)
            _collect_refs_and_calls([st[6]], refs, calls); _collect_refs_and_calls(st[7], refs, calls)


def _check_dead_locals(stmts, owner, file, macro_params=()):
    refs = set()
    _collect_refs_and_calls(stmts, refs, set())

    def walk(block):
        terminated = False
        for st in block:
            ln, k = st[-1], st[0]
            if terminated: raise Skl2CompileError("E_DEAD_CODE", f"unreachable statement after return in {owner}", file, ln)
            if k == "return": terminated = True
            elif k == "shared" and st[2] not in refs: raise Skl2CompileError("E_DEAD_CODE", f"unused shared array {st[2]!r} in {owner}", file, ln)
            elif k in ("decl", "reg_array") and st[3] not in refs and st[3] not in macro_params:
                raise Skl2CompileError("E_DEAD_CODE", f"unused local register {st[3]!r} in {owner}", file, ln)
            elif k in ("if", "if_constexpr"):
                if walk(st[2]) and (walk(st[3]) if st[3] else False): terminated = True
            elif k in ("unroll", "for", "pipeline_for", "while"):
                walk(st[2] if k == "while" else st[4 if k == "unroll" else 7])
        return terminated

    walk(stmts)


def _check_pdl(kernel, macros):
    all_calls = set()
    _collect_refs_and_calls(kernel["body"], set(), all_calls)
    seen_m, queue = set(), [c for c in all_calls if c in macros]
    while queue:
        mn = queue.pop()
        if mn in seen_m: continue
        seen_m.add(mn)
        mc = set()
        _collect_refs_and_calls(macros[mn]["body"], set(), mc)
        all_calls |= mc
        queue.extend(c for c in mc if c in macros and c not in seen_m)
    if not kernel.get("attrs", {}).get("pdl") and not (all_calls & (PDL_WAIT_CALLS | PDL_RELEASE_CALLS)):
        return
    file, name = kernel["file"], kernel["name"]

    def step(stmts, acq, rel, mstack=()):
        for st in stmts:
            ln, k = st[-1], st[0]
            if k == "expr" and st[1][0] == "call" and st[1][1] in macros:
                cm = st[1][1]
                if cm in mstack:
                    raise Skl2CompileError("E_MACRO_RECURSION", f"recursive macro expansion: {' -> '.join(mstack + (cm,))}", file, ln)
                acq, rel, exited = step(macros[cm]["body"], acq, rel, mstack + (cm,))
                if exited: return acq, rel, True
                continue
            calls = []
            if k == "expr": _walk_expr(st[1], calls=calls)
            elif k == "decl" and st[4] is not None: _walk_expr(st[4], calls=calls)
            elif k == "assign": _walk_expr(st[3], calls=calls)
            for c in calls:
                if c in PDL_WAIT_CALLS: acq = True
                elif c in PDL_RELEASE_CALLS: rel = True
                elif c in STORE_CALLS and not acq:
                    raise Skl2CompileError("E_PDL_HAZARD", f"PDL kernel {name} performs global write {c}() before acqbulk()/pdl_wait()", file, ln)
            if k == "return":
                if not rel: raise Skl2CompileError("E_PDL_HAZARD", f"PDL kernel {name} returns without calling preexit()/pdl_release()", file, ln)
                return acq, rel, True
            if k in ("if", "if_constexpr"):
                a1, r1, e1 = step(st[2], acq, rel, mstack)
                if st[3]:
                    a2, r2, e2 = step(st[3], acq, rel, mstack)
                    if e1 and e2: return a1 and a2, r1 and r2, True
                    acq, rel = (a2, r2) if e1 else ((a1, r1) if e2 else (a1 and a2, r1 and r2))
                elif not e1:
                    acq, rel = acq and a1, rel and r1
            elif k == "unroll":
                acq, rel, exited = step(st[4], acq, rel, mstack)
                if exited: return acq, rel, True
            elif k in ("for", "pipeline_for", "while"):
                step(st[2] if k == "while" else st[7], acq, rel, mstack)
        return acq, rel, False

    _, rel_end, exited = step(kernel["body"], False, False)
    if not exited and not rel_end:
        raise Skl2CompileError("E_PDL_HAZARD", f"PDL kernel {name} exits without calling preexit()/pdl_release()", file, kernel["line"])


def _debt_key(path):
    p = str(path).replace("\\", "/")
    idx = p.find("skl2/")
    return p[idx:] if idx >= 0 else p


def _walk_stmt_exprs(stmts, fn, unrolls=()):
    for st in stmts:
        k, ln = st[0], st[-1]
        if k in ("shared", "reg_array"): fn(st[3 if k == "shared" else 4], unrolls, ln)
        elif k == "decl" and st[4] is not None: fn(st[4], unrolls, ln)
        elif k == "assign": fn(st[2], unrolls, ln); fn(st[3], unrolls, ln)
        elif k == "expr": fn(st[1], unrolls, ln)
        elif k in ("if", "if_constexpr"): fn(st[1], unrolls, ln); _walk_stmt_exprs(st[2], fn, unrolls); _walk_stmt_exprs(st[3], fn, unrolls)
        elif k == "while": fn(st[1], unrolls, ln); _walk_stmt_exprs(st[2], fn, unrolls)
        elif k == "unroll": fn(st[2], unrolls, ln); fn(st[3], unrolls, ln); _walk_stmt_exprs(st[4], fn, unrolls + (st[1],))
        elif k in ("for", "pipeline_for"):
            fn(st[4], unrolls, ln); fn(st[5], unrolls, ln)
            _walk_stmt_exprs([st[6]], fn, unrolls); _walk_stmt_exprs(st[7], fn, unrolls)


def _check_ternary_and_macros(unit):
    const_base, macros = set(unit["consts"]) | set(unit["codecs"]) | set(unit["epilogues"]), unit["macros"]
    macro_uses = {}
    for mn, m in macros.items():
        cnt = {p: 0 for p in m["params"]}
        def _cnt_e(e, _u, _ln, c=cnt):
            rs = []
            _walk_expr(e, refs=rs)
            for r in rs:
                if r in c: c[r] += 1
        _walk_stmt_exprs(m["body"], _cnt_e)
        macro_uses[mn] = cnt
    tern_counts, me_counts = {}, {}

    def check_tern_expr(e, consts, owner, file, ln):
        if not isinstance(e, tuple): return
        k = e[0]
        if k == "ternary":
            cr, cc = [], []
            _walk_expr(e[1], refs=cr, calls=cc)
            if cc or not set(cr).issubset(consts):
                bc = []
                _walk_expr(e[2], calls=bc); _walk_expr(e[3], calls=bc)
                bad = [c for c in bc if c.startswith(MEM_CALL_PREFIXES)]
                if bad:
                    dk = _debt_key(file)
                    tern_counts[dk] = tern_counts.get(dk, 0) + 1
                    if tern_counts[dk] > TERNARY_MEM_DEBT.get(dk, 0):
                        raise Skl2CompileError("E_EAGER_TERNARY_MEM", f"runtime ternary evaluates memory op {bad[0]}() eagerly in {owner}; use an if statement", file, ln)
            for a in e[1:4]: check_tern_expr(a, consts, owner, file, ln)
        elif k == "call":
            for a in e[2]: check_tern_expr(a, consts, owner, file, ln)
        elif k in ("un", "field"): check_tern_expr(e[2 if k == "un" else 1], consts, owner, file, ln)
        elif k in ("bin", "index"): check_tern_expr(e[2 if k == "bin" else 1], consts, owner, file, ln); check_tern_expr(e[3 if k == "bin" else 2], consts, owner, file, ln)

    def check_me_stmts(stmts, owner, file):
        for st in stmts:
            if st[0] == "expr" and st[1][0] == "call" and st[1][1] in macros:
                mn = st[1][1]
                for p, arg in zip(macros[mn]["params"], st[1][2]):
                    if macro_uses[mn][p] > 1:
                        cs = []
                        _walk_expr(arg, calls=cs)
                        bad = [c for c in cs if c.startswith(LOAD_CALL_PREFIXES) and not c.startswith("ldgsts")]
                        if bad:
                            dk = _debt_key(file)
                            me_counts[dk] = me_counts.get(dk, 0) + 1
                            if me_counts[dk] > MACRO_MULTI_EVAL_DEBT.get(dk, 0):
                                raise Skl2CompileError("E_MACRO_MULTI_EVAL", f"passing memory load {bad[0]}() to multi-use param {p!r} ({macro_uses[mn][p]}x) of macro {mn} in {owner}; bind to a reg first", file, st[-1])
            for b in _sub_blocks(st): check_me_stmts(b, owner, file)

    for mn, m in macros.items():
        _walk_stmt_exprs(m["body"], lambda e, u, ln, o=f"macro {mn}", f=m["file"], mp=set(m["params"]): check_tern_expr(e, const_base | mp | set(u), o, f, ln))
        check_me_stmts(m["body"], f"macro {mn}", m["file"])
    for k in list(unit["templates"].values()) + list(unit["kernels"]):
        tp, o, f = set(k.get("tparams", ())), f"kernel {k['name']}", k["file"]
        _walk_stmt_exprs(k["body"], lambda e, u, ln, oo=o, ff=f, t=tp: check_tern_expr(e, const_base | t | set(u), oo, ff, ln))
        check_me_stmts(k["body"], o, f)


def _check_hygiene_scopes_and_breaks(unit):
    consts, globals_ok, macros = set(unit["consts"]), set(unit["consts"]) | set(unit["codecs"]) | set(unit["epilogues"]), unit["macros"]
    out_decl_idx = {}
    for mn, m in macros.items():
        decls = {s[3] for s in _flat_stmts(m["body"]) if s[0] in ("decl", "reg_array")}
        idxs = {i for i, p in enumerate(m["params"]) if p in decls}
        if idxs: out_decl_idx[mn] = idxs

    def walk(stmts, owner, file, scope, bound, loop_stack, check_free):
        sc, bd = set(scope), (set(bound) if bound is not None else None)
        def check_e(e, ln):
            if not check_free: return
            rs = []
            _walk_expr(e, refs=rs)
            for r in rs:
                if r not in bd:
                    raise Skl2CompileError("E_MACRO_HYGIENE", f"{owner} references free variable {r!r}; pass it as a parameter", file, ln)
        def decl_nm(nm, ln):
            if nm in consts: raise Skl2CompileError("E_CONST_SHADOW", f"local {nm!r} shadows const {nm!r} in {owner}", file, ln)
            if nm in sc: raise Skl2CompileError("E_REDECL", f"redeclaration of {nm!r} in same scope in {owner}", file, ln)
            sc.add(nm)
            if bd is not None: bd.add(nm)
        for st in stmts:
            k, ln = st[0], st[-1]
            if k == "shared": check_e(st[3], ln); decl_nm(st[2], ln)
            elif k == "reg_array": check_e(st[4], ln); decl_nm(st[3], ln)
            elif k == "decl":
                if st[4] is not None: check_e(st[4], ln)
                decl_nm(st[3], ln)
            elif k == "assign": check_e(st[2], ln); check_e(st[3], ln)
            elif k == "expr":
                if st[1][0] == "call" and st[1][1] in out_decl_idx:
                    odi = out_decl_idx[st[1][1]]
                    for ai, a in enumerate(st[1][2]):
                        if ai in odi and a[0] == "ident":
                            if bd is not None: bd.add(a[1])
                        else: check_e(a, ln)
                else: check_e(st[1], ln)
            elif k == "break":
                if not loop_stack:
                    if not check_free: raise Skl2CompileError("E_BREAK", f"break statement outside of loop in {owner}", file, ln)
                elif loop_stack[-1] == "pipeline_for":
                    raise Skl2CompileError("E_PIPELINE_BREAK", f"break is not allowed inside pipeline for in {owner}", file, ln)
            elif k in ("if", "if_constexpr"):
                check_e(st[1], ln)
                b1 = walk(st[2], owner, file, (), bd, loop_stack, check_free)
                b2 = walk(st[3], owner, file, (), bd, loop_stack, check_free)
                if k == "if_constexpr" and bd is not None: bd.update(b1 | b2)
            elif k == "while": check_e(st[1], ln); walk(st[2], owner, file, (), bd, loop_stack + ("while",), check_free)
            elif k == "unroll":
                check_e(st[2], ln); check_e(st[3], ln)
                if st[1] in consts: raise Skl2CompileError("E_CONST_SHADOW", f"unroll var {st[1]!r} shadows const {st[1]!r} in {owner}", file, ln)
                walk(st[4], owner, file, (st[1],), (bd | {st[1]}) if bd is not None else None, loop_stack, check_free)
            elif k in ("for", "pipeline_for"):
                check_e(st[4], ln)
                if st[3] in consts: raise Skl2CompileError("E_CONST_SHADOW", f"loop var {st[3]!r} shadows const {st[3]!r} in {owner}", file, ln)
                bd2 = (bd | {st[3]}) if bd is not None else None
                if check_free:
                    rs = []
                    _walk_expr(st[5], refs=rs); _walk_expr(st[6][2], refs=rs); _walk_expr(st[6][3], refs=rs)
                    for r in rs:
                        if r not in bd2: raise Skl2CompileError("E_MACRO_HYGIENE", f"{owner} references free variable {r!r}; pass it as a parameter", file, ln)
                walk(st[7], owner, file, (st[3],), bd2, loop_stack + (k,), check_free)
        return bd if bd is not None else set()

    for mn, m in macros.items():
        walk(m["body"], f"macro {mn}", m["file"], set(m["params"]), globals_ok | set(m["params"]), (), True)
    for k in list(unit["templates"].values()) + list(unit["kernels"]):
        walk(k["body"], f"kernel {k['name']}", k["file"], {p["name"] for p in k["params"]}, None, (), False)


def check_anti_slop(unit, allow_unused_lib=False):
    _check_hygiene_scopes_and_breaks(unit)
    _check_ternary_and_macros(unit)
    dup_items, all_calls = [], set()
    used_templates = {inst["template"] for inst in unit["instantiations"]}
    for mname, m in unit["macros"].items():
        ccn, depth = _ccn_and_depth(m["body"])
        if ccn + 1 > MAX_CCN or depth > MAX_NESTING:
            raise Skl2CompileError("E_COMPLEXITY", f"macro {mname} has CCN={ccn + 1} (max {MAX_CCN}) and nesting={depth} (max {MAX_NESTING})", m["file"], m["line"])
        _check_dead_locals(m["body"], f"macro {mname}", m["file"], set(m["params"]))
        dup_items.append((f"macro {mname}", m["file"], m["body"]))
        _collect_refs_and_calls(m["body"], set(), all_calls)
    for k in list(unit["templates"].values()) + list(unit["kernels"]):
        name, sc = k["name"], _count_stmts(k["body"])
        if sc > MAX_KERNEL_STMTS:
            raise Skl2CompileError("E_KERNEL_TOO_LONG", f"kernel {name} has {sc} statements (max {MAX_KERNEL_STMTS}); compose with macro/codec/epilogue", k["file"], k["line"])
        ccn, depth = _ccn_and_depth(k["body"])
        if ccn + 1 > MAX_CCN or depth > MAX_NESTING:
            raise Skl2CompileError("E_COMPLEXITY", f"kernel {name} has CCN={ccn + 1} (max {MAX_CCN}) and nesting={depth} (max {MAX_NESTING})", k["file"], k["line"])
        _check_dead_locals(k["body"], f"kernel {name}", k["file"])
        _check_pdl(k, unit["macros"])
        _collect_refs_and_calls(k["body"], set(), all_calls)
        dup_items.append((f"kernel {name}", k["file"], k["body"]))
    _check_dup_subtrees(dup_items, window=DUP_WINDOW, norm_consts=True)
    if not allow_unused_lib:
        for mname, m in unit["macros"].items():
            if mname not in all_calls and not m.get("attrs", {}).get("export"):
                raise Skl2CompileError("E_DEAD_CODE", f"unused macro {mname!r}", m["file"], m["line"])
        for tname, tpl in unit["templates"].items():
            if tname not in used_templates and not tpl.get("attrs", {}).get("export"):
                raise Skl2CompileError("E_DEAD_CODE", f"uninstantiated template kernel {tname!r}", tpl["file"], tpl["line"])
        for k in unit["kernels"]:
            if k.get("private"):
                raise Skl2CompileError("E_DEAD_CODE", f"uninstantiated private kernel {k['name']!r}", k["file"], k["line"])
