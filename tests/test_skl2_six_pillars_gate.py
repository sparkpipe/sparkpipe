#!/usr/bin/env python3
import os
import subprocess
import sys
import tempfile

MUTATIONS = [
    ("K1", "skl2_pillar_compiler.c", 'return SKL2_PILLAR_ERR_CUDA_TAINT;', 'return SKL2_PILLAR_OK;'),
    ("K2_lmem", "skl2_pillar_compiler.c", 'b->lmem_bytes != 0u', 'b->lmem_bytes > 16u'),
    ("K2_smem", "skl2_pillar_compiler.c", 'b->smem_budget[0] > b->smem_budget[1]', 'b->smem_budget[0] > 65536u'),
    ("K3_ssa", "skl2_pillar_compiler.c", 'u->def_site[1] < u->use_site[1]', 'u->def_site[1] <= u->use_site[1]'),
    ("K3_live", "skl2_pillar_compiler.c", 'cfg->use_mask[b] | (nout & (~cfg->def_mask[b]))', 'cfg->use_mask[b]'),
    ("K4_isel", "skl2_pillar_compiler.c", '0x223u', '0x210u'),
    ("K4_enc", "skl2_pillar_compiler.c", '(pbits << 12u)', '(pbits << 11u)'),
    ("K5_bar", "skl2_pillar_safety.c", 'sites[i].block_and_depth[1] != 0u', 'sites[i].block_and_depth[1] > 2u'),
    ("K5_smem", "skl2_pillar_safety.c", 'end_a <= bars[k] && bars[k] <= start_b', 'end_a <= start_b'),
    ("K6_int", "skl2_pillar_safety.c", 'spec->ref_u32[i] == spec->cand_u32[i]', 'spec->ref_u32[i] >= 0u'),
    ("K6_f32", "skl2_pillar_safety.c", 'diff <= bound ? 1 : 0', '1'),
    ("K7_sig", "skl2_pillar_safety.c", 'threads > 1024ULL', 'threads > 4096ULL'),
    ("K7_aln", "skl2_pillar_safety.c", '(a->ptr_or_val % (uint64_t)al) != 0ULL', '0'),
    ("K8_tail", "skl2_pillar_safety.c", '(lane < (plan->geom[2] - plan->geom[0]))', '(lane <= (plan->geom[2] - plan->geom[0]))'),
    ("K9_red", "skl2_pillar_runtime.c", 'lane[i] = lane[i] + lane[i + delta];', 'lane[i] = lane[i] - lane[i + delta];'),
    ("K10_qnt", "skl2_pillar_runtime.c", 'ldexpf(1.0f, (int32_t)ue8 - 127)', 'ldexpf(1.0f, (int32_t)ue8 - 126)'),
    ("K11_grp", "skl2_pillar_runtime.c", '(p->new_device_ptr & 63ULL) != 0ULL', '0'),
    ("K12_prg", "skl2_pillar_runtime.c", 'q->ring[3] -= 1u;', 'q->ring[3] += 0u;'),
    ("K13_spc", "skl2_pillar_runtime.c", 't->draft_tok[j] == t->target_tok[cur]', 't->draft_tok[j] != t->target_tok[cur]'),
    ("K14_mdl", "skl2_pillar_compiler.c", 'inp->comment_count != 0u || inp->dup_window_hits != 0u', '0'),
    ("T1_trn", "skl2_pillar_train.c", 'spec->cfg[0] >= 32u', 'spec->cfg[0] >= 64u'),
    ("T2_adj", "skl2_pillar_train.c", 'double bx0 = c * dy[0] + s * dy[1];', 'double bx0 = c * dy[0] - s * dy[1];'),
    ("T3_upc", "skl2_pillar_train.c", 'bank->alpha_dom[d] = 0.0f;', 'bank->alpha_dom[d] = 1.0f;'),
    ("T4_fkl", "skl2_pillar_train.c", 'spec->dlogits_f32[j] = coeff * pj - c_tgt;', 'spec->dlogits_f32[j] = coeff * pj + c_tgt;'),
]


def resolve_root():
    here = os.path.dirname(os.path.abspath(__file__))
    return os.path.dirname(here)


def compile_and_run(cc, inc_dir, srcs, out_bin):
    cmd = [cc, "-std=c11", "-O1", "-Wall", "-Wextra", "-Werror", f"-I{inc_dir}"] + srcs + ["-lm", "-o", out_bin]
    c = subprocess.run(cmd, capture_output=True, text=True)
    if c.returncode != 0:
        return False, f"compile failed: {c.stderr}"
    try:
        r = subprocess.run([out_bin], capture_output=True, text=True, timeout=3)
    except subprocess.TimeoutExpired:
        return False, "timeout (non-terminating mutant killed)"
    return r.returncode == 0, r.stdout + r.stderr


def main():
    root = resolve_root()
    cc = os.environ.get("CC", "cc")
    inc_dir = os.path.join(root, "include")
    pillar_dir = os.path.join(root, "skl2", "pillars")
    pillar_files = [
        "skl2_pillar_compiler.c",
        "skl2_pillar_safety.c",
        "skl2_pillar_runtime.c",
        "skl2_pillar_train.c",
    ]
    base_srcs = [os.path.join(pillar_dir, f) for f in pillar_files]
    unit_test = os.path.join(root, "tests", "unit", "test_skl2_six_pillars.c")
    proof_k = os.path.join(root, "tests", "proofs", "proof_skl2_family_k.c")
    proof_t = os.path.join(root, "tests", "proofs", "proof_skl2_family_t.c")

    with tempfile.TemporaryDirectory() as td:
        for label, entry in [
            ("unit", unit_test),
            ("proof_k", proof_k),
            ("proof_t", proof_t),
        ]:
            ok, out = compile_and_run(cc, inc_dir, base_srcs + [entry], os.path.join(td, label))
            if not ok:
                print(f"FAIL baseline {label}: {out}", file=sys.stderr)
                return 1

        killed = 0
        total = len(MUTATIONS)
        for tag, fname, needle, repl in MUTATIONS:
            mdir = os.path.join(td, f"mut_{tag}")
            os.makedirs(mdir, exist_ok=True)
            mut_srcs = []
            found = False
            for f in pillar_files:
                src_p = os.path.join(pillar_dir, f)
                dst_p = os.path.join(mdir, f)
                with open(src_p, "r", encoding="utf-8") as fh:
                    txt = fh.read()
                if f == fname:
                    if needle not in txt:
                        print(f"FAIL mutant anchor missing for {tag}: {needle}", file=sys.stderr)
                        return 1
                    txt = txt.replace(needle, repl, 1)
                    found = True
                with open(dst_p, "w", encoding="utf-8") as fh:
                    fh.write(txt)
                mut_srcs.append(dst_p)
            if not found:
                print(f"FAIL file not matched for {tag}", file=sys.stderr)
                return 1
            ok_u, _ = compile_and_run(cc, inc_dir, mut_srcs + [unit_test], os.path.join(mdir, "u"))
            ok_k, _ = compile_and_run(cc, inc_dir, mut_srcs + [proof_k], os.path.join(mdir, "pk"))
            ok_t, _ = compile_and_run(cc, inc_dir, mut_srcs + [proof_t], os.path.join(mdir, "pt"))
            if not (ok_u and ok_k and ok_t):
                killed += 1
            else:
                print(f"SURVIVED mutant {tag}", file=sys.stderr)

        rate = (100.0 * killed) / float(total)
        print(f"PASS skl2 six-pillar differential mutation gate: killed {killed}/{total} ({rate:.1f}% >= 80.0%)")
        if rate < 80.0:
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
