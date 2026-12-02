#!/usr/bin/env python3
import argparse
from pathlib import Path
import struct
import subprocess
import tempfile

import numpy as np
from host_c_compiler import compile_host_c

ROOT = Path(__file__).resolve().parents[1]


def bf16(values):
    bits = np.asarray(values, dtype=np.float32).view(np.uint32)
    return ((bits + 0x7fff + ((bits >> 16) & 1)) >> 16).astype(np.uint16)


def fp32(values):
    return (values.astype(np.uint32) << 16).view(np.float32)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--kernel", type=Path, default=ROOT / "tests" / "host_c" / "tp_reduce_ref.h")
    args = parser.parse_args()
    source = r'''
#include "TP_KERNEL"
#include <stdio.h>
#include <string.h>
static uint16_t input[16][17 * 4096], output[4][17 * 4096 + 8];
static float sums[16][17 * 4096 + 8], groups[4][17 * 4096 + 8];
static void fold(float *destination, LmTpF32Contributions inputs, uint32_t elements)
{
	uint32_t idx;
	for ( idx = 0u; idx < elements + 8u; idx++ )
		LmTpF32SumStep(destination, inputs, elements, idx);
}
int main(void)
{
	uint32_t header[3], degree, elements, rank, group, other, index;
	LmTpF32Contributions inputs;
	if ( fread(header, 4, 3, stdin) != 3 )
		return 1;
	degree = header[0];
	elements = header[1] * header[2];
	if ( (degree != 4u && degree != 16u) || elements == 0u || elements > 17u * 4096u )
		return 2;
	for ( rank = 0u; rank < degree; rank++ )
	{
		if ( fread(input[rank], 2, elements, stdin) != elements )
			return 3;
		for ( index = elements; index < elements + 8u; index++ )
			sums[rank][index] = 12345.0f;
		for ( index = 0u; index < elements + 8u; index++ )
			LmTpBf16ToF32Step(sums[rank], input[rank], elements, index);
	}
	for ( rank = 0u; rank < degree; rank += 2u )
	{
		memset(&inputs, 0, sizeof(inputs));
		inputs.rank[rank] = sums[rank];
		inputs.rank[rank + 1u] = sums[rank + 1u];
		fold(sums[rank], inputs, elements);
	}
	for ( rank = 0u; rank < degree; rank += 4u )
	{
		memset(&inputs, 0, sizeof(inputs));
		inputs.rank[rank] = sums[rank];
		inputs.rank[rank + 2u] = sums[rank + 2u];
		fold(sums[rank], inputs, elements);
		memcpy(groups[rank / 4u], sums[rank], elements * sizeof(float));
	}
	for ( group = 0u; group < degree / 4u; group++ )
	{
		if ( degree == 16u )
		{
			memset(&inputs, 0, sizeof(inputs));
			for ( other = 0u; other < degree / 4u; other++ )
				inputs.rank[other * 4u] = other == group ? sums[group * 4u] : groups[other];
			fold(sums[group * 4u], inputs, elements);
		}
		memset(output[group], 0xa5, sizeof(output[group]));
		for ( index = 0u; index < elements + 8u; index++ )
			LmTpF32ToBf16Step(output[group], sums[group * 4u], elements, index);
		if ( fwrite(output[group], 2, elements + 8u, stdout) != elements + 8u )
			return 4;
	}
	for ( rank = 0u; rank < degree; rank++ )
		for ( index = elements; index < elements + 8u; index++ )
			if ( sums[rank][index] != 12345.0f )
				return 5;
	return 0;
}
'''.replace("TP_KERNEL", str(args.kernel.resolve()))
    rng = np.random.default_rng(1616)
    cases = 0
    with tempfile.TemporaryDirectory(prefix="tp-f32-tree-") as directory:
        path = Path(directory)
        (path / "probe.c").write_text(source)
        compile_host_c(
            path / "probe.c",
            path / "probe",
            include_dirs=(ROOT / "inference" / "kernels",),
            link_emu=False,
            skl2_headers=(),
            opt="-O2",
        )
        for degree in (4, 16):
            for rows in (1, 3, 17):
                for width in (7, 257, 4096):
                    values = bf16(rng.integers(-8192, 8193, (degree, rows * width)) / 64)
                    values[:, 0] = 0
                    values[:4, 0] = bf16([256, 1, -256, 0])
                    answer = bf16(np.sum(fp32(values).astype(np.float64), axis=0))
                    expected = np.full((degree // 4, rows * width + 8), 0xa5a5, dtype=np.uint16)
                    expected[:, :rows * width] = answer
                    data = struct.pack("<3I", degree, rows, width) + values.tobytes()
                    actual = np.frombuffer(
                        subprocess.run([str(path / "probe")], input=data, capture_output=True, check=True, timeout=20).stdout,
                        dtype=np.uint16,
                    ).reshape(expected.shape)
                    if not np.array_equal(actual, expected):
                        raise RuntimeError(f"FP32 tree mismatch TP{degree} B{rows} width={width}: {np.count_nonzero(actual != expected)}")
                    cases += 1
    print(f"PASS {cases} actual FP32 tree arithmetic cases: TP4/TP16, B1/B3/B17, all group roots, aliasing, cancellation and bounds")


if __name__ == "__main__":
    main()
