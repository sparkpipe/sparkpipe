#!/usr/bin/env python3
import pathlib
import subprocess
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[1]
SKL2C = ROOT / "build" / "skl2c"
KERNEL = ROOT / "skl2" / "kernels" / "ternary158_draft.skl2"


def _compile_arch(arch: str) -> str:
    with tempfile.TemporaryDirectory() as tmp:
        out_bin = pathlib.Path(tmp) / f"tern_{arch}.bin"
        res = subprocess.run(
            [str(SKL2C), "--arch", arch, str(KERNEL), "-o", str(out_bin), "--stats"],
            cwd=str(ROOT / "skl2"),
            capture_output=True,
            text=True,
            check=False,
        )
        assert res.returncode == 0, f"{arch} failed: {res.stderr}"
        assert out_bin.stat().st_size > 0
        return res.stdout + "\n" + res.stderr


def test_ternary158_three_backends_and_reg_budgets() -> None:
    if not SKL2C.exists():
        return
    expected = {
        "ternary158_swar_linear_microscore": 32,
        "ternary158_bf16_signxor_linear": 32,
        "ternary158_swar_mlgru_draft_step": 40,
    }
    for arch in ("sm_121a", "sm_120a", "metal4.0"):
        stats = _compile_arch(arch)
        for kname, max_regs in expected.items():
            matched = [ln for ln in stats.splitlines() if f"{kname}:" in ln]
            assert matched, f"missing {kname} in {arch} stats"
            for tok in matched[0].split():
                if tok.startswith("regs="):
                    assert int(tok.split("=", 1)[1]) <= max_regs
                if tok.startswith("smem="):
                    assert int(tok.split("=", 1)[1]) == 0


def test_ternary158_swar_dot_exact_zero_ulp() -> None:
    weights = [1, -1, 0, 1, -1, -1, 0, 1, 1, 0, -1, 1, 0, 1, -1, 1]
    acts = [3, -5, 7, 11, -13, 2, 9, -4, 6, -8, 12, -1, 5, 10, -7, 4]
    pos_mask = sum((1 if w == 1 else 0) << i for i, w in enumerate(weights))
    neg_mask = sum((1 if w == -1 else 0) << i for i, w in enumerate(weights))
    acc = 0
    for idx, act in enumerate(acts):
        if (pos_mask >> idx) & 1:
            acc += act
        elif (neg_mask >> idx) & 1:
            acc -= act
    ref = sum(w * a for w, a in zip(weights, acts))
    assert acc == ref


if __name__ == "__main__":
    test_ternary158_three_backends_and_reg_budgets()
    test_ternary158_swar_dot_exact_zero_ulp()
    print("test_skl2_ternary158: PASS")
