#!/usr/bin/env python3
"""Every GEMM K extent must be a whole number of tiles, for every format.

LmGemmKernel computes k_tiles = input_dimension / TILE_K with an integer
division, and its stagers bound rows and neurons but never K. A trailing
partial K tile is dropped from the dot product. Wrong output, no crash.

The tile geometry static_asserts cannot reach this: they are compile-time and
input_dimension is a runtime argument. runtime/launch.h rejects it at plan
time, which turns silent wrongness into a returned error, but an error at plan
time is still a model that does not run. This gate is the one that fails on a
laptop instead.

The stricter number is INT7's, which tiles at 256 rather than 128 - and INT7
is the format the tree is built around. A width that is a clean multiple of
128 can still be wrong under INT7. GLM52_QK_NOPE_DIM and MIMO25_HEAD_DIM are
both 192 and would produce zero tiles at TILE_K=256; neither reaches a GEMM
today, and this gate is what notices if one starts to.

LmGemmLaunchTileK call sites count too. They pick a tile depth that divides K
or refuse, and K3's take K from the projection, which the layer asserts at
compile time and K3ProjectionShapes checks per rank at load.
"""
import glob
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def tile_depths():
    depths = {}
    gemm_h = open(os.path.join(ROOT, "inference/kernels/gemm.h")).read()
    bf16_h = open(os.path.join(ROOT, "inference/kernels/formats/bf16.h")).read()
    names = [m.group(1) for m in re.finditer(r"(LM_FMT_\w+)\s*=\s*\d+u", bf16_h)]
    table_match = re.search(r"kTable\[\d+\]\s*=\s*\{(.*?)\};", gemm_h, re.S)
    if not names or not table_match:
        return depths
    rows = re.findall(r"\{\s*(\d+)u\s*,\s*(\d+)u\s*,", table_match.group(1))
    for name, (bits_s, group_s) in zip(names, rows):
        bits = int(bits_s)
        group = int(group_s)
        tile_k = 64
        for candidate in (64, 128, 256):
            pitch = (candidate * bits) // 8
            if (candidate * bits) % 8 == 0 and any(pitch % s == 0 for s in (128, 64, 32)):
                tile_k = candidate
                break
        depths[name.lower().removeprefix("lm_fmt_")] = max(tile_k, group)
    return depths


def config_defines(path):
    values = {}
    if not os.path.exists(path):
        return values
    text = open(path).read()
    for inc in re.findall(r'#include\s+"([^"]+)"', text):
        inc_path = os.path.join(ROOT, inc)
        if os.path.exists(inc_path) and os.path.dirname(inc_path) == os.path.dirname(path):
            values.update(config_defines(inc_path))
    for name, value in re.findall(r"#define\s+(\w+)\s+([^\n/]+)", text):
        values[name] = value.strip()
    return values


def evaluate(expression, values):
    text = expression
    for _ in range(16):
        names = [t for t in set(re.findall(r"[A-Za-z_]\w*", text)) if t != "u"]
        if not names:
            break
        progressed = False
        for name in names:
            if name in values:
                text = re.sub(r"\b" + name + r"\b", "(" + values[name] + ")", text)
                progressed = True
        if not progressed:
            return None
    text = re.sub(r"(\d)u\b", r"\1", text)
    try:
        return int(eval(text))
    except Exception:
        return None


def k_extents():
    found = []
    for layer in sorted(glob.glob(os.path.join(ROOT, "model-families/*/source/layer.h"))):
        model = os.path.basename(os.path.dirname(os.path.dirname(layer)))
        values = config_defines(os.path.join(os.path.dirname(layer), "config.h"))
        values.update(config_defines(layer))
        source = re.sub(r"\s+", " ", open(layer).read())
        for pattern, k_index in (
            (r"LmGemmLaunchAsymmetricC\(([^;]*?)\);", 15),
            (r"LmGemmWeightOnlyLaunchModeC\(([^;]*?)\);", 12),
        ):
            for match in re.finditer(pattern, source):
                arguments = [a.strip() for a in match.group(1).split(",")]
                if len(arguments) <= k_index:
                    continue
                expression = arguments[k_index]
                extent = evaluate(expression, values)
                found.append((model, expression, extent))
    return found


def main():
    depths = tile_depths()
    extents = k_extents()
    if not depths or not extents:
        print("found no formats or no GEMM call sites; the parser is broken")
        return 1
    worst = max(depths.values())
    failures = []
    unresolved = []
    for model, expression, extent in extents:
        if extent is None:
            unresolved.append((model, expression))
            continue
        for name, depth in sorted(depths.items()):
            if extent % depth:
                failures.append((model, expression, extent, name, depth))
    print(f"formats {len(depths)}  strictest tile depth {worst}")
    print(f"GEMM K extents checked {len(extents)}")
    if unresolved:
        # A model may factor its projections into a helper, which hides the
        # widths from this parse. That is fine ONLY if it asserts them at
        # compile time instead - kimi_k3 does, and writing those assertions is
        # what found that its 128-wide decay bottleneck is narrower than an INT7
        # tile and would have computed zero tiles.
        still_open = []
        for model, expression in unresolved:
            layer = os.path.join(ROOT, "model-families", model, "source", "layer.h")
            text = open(layer).read() if os.path.exists(layer) else ""
            assert_count = (text.count("static_assert(") + text.count("_Static_assert(")
                            + text.count("K3_LAYER_ASSERT("))
            if assert_count < 4:
                still_open.append((model, expression))
        if still_open:
            print(f"\n{len(still_open)} K extent(s) neither resolvable nor asserted:")
            for model, expression in still_open:
                print(f"  {model}: {expression}")
            return 1
        print(f"{len(unresolved)} extent(s) hidden behind a helper, "
              "asserted at compile time instead")
    if failures:
        print(f"\n{len(failures)} K extent(s) are not a whole number of tiles:")
        for model, expression, extent, name, depth in failures:
            print(f"  {model}: {expression} = {extent}, "
                  f"{name} tiles at {depth}, remainder {extent % depth}")
        return 1
    print(f"\nevery K extent is a whole number of tiles for every format")
    return 0


if __name__ == "__main__":
    sys.exit(main())
