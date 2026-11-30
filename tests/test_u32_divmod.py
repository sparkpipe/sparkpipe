"""Run the shipped u32_divmod macro on the CPU backend against a bit-serial division and the exact quotient identity."""
import ctypes
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tests"))
sys.path.insert(0, str(ROOT / "skl2" / "compiler" / "skl2c"))

import skl2_ast_c99

_, fns, _ = skl2_ast_c99.compile_and_load([("tests/cuda/u32_divmod_check.skl2", ["u32_divmod_random", "u32_divmod_sweep"])])
out = (ctypes.c_uint32 * 4)()
address = ctypes.addressof(out)
pairs = 0
for mode in (0, 1):
    for seed in (1, 77, 20261130):
        fns["u32_divmod_random"](8, 1, 1, 0, address, seed, 256, mode)
        pairs += 8 * 256 * 256
        assert out[0] == 0, f"mode {mode} seed {seed}: {out[0]} divisions differ from the bit-serial loop, such as {out[1]} / {out[2]}"
divisors = 0
for base in (0, 2048, 65000, (1 << 24) - 1024, (1 << 31) - 1024, 0x55555000, 0xAAAAA800, (1 << 32) - 2048):
    fns["u32_divmod_sweep"](8, 1, 1, 0, address, base)
    divisors += 8 * 256
    assert out[0] == 0, f"divisors from {base}: {out[0]} wrong results, such as {out[1]} / {out[2]}"
print(f"PASS u32_divmod on the CPU backend: {pairs} random pairs equal the bit-serial loop, division by zero included; {divisors} divisors exact at 2^32-1, at the last multiple and beside it")
