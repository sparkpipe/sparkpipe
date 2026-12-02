import pathlib
import subprocess
import tempfile

from host_c_compiler import compile_host_c

ROOT = pathlib.Path(__file__).resolve().parents[1]


def main():
    source_text = r'''
#include "tests/host_c/h1_emu.h"
#include "inference/kernels/norm.h"
#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
static uint16_t input[294], output[149];
static float HostBf16ToFloat(uint16_t x)
{
	return SparkMathBf16ToFloat(x);
}
static uint16_t HostFloatToBf16(float x)
{
	return SparkMathFloatToBf16(x);
}
int main(void)
{
	float values[7] = {-20.0f, -10.0f, -1.0f, 0.0f, 1.0f, 10.0f, 20.0f};
	uint32_t row, i, j;
	float gate, up, expected, actual;
	H1EmuInit();
	for (row = 0; row < 3; row++)
		for (i = 0; i < 7; i++)
			for (j = 0; j < 7; j++)
			{
				input[row * 98 + i * 7 + j] = HostFloatToBf16(values[j]);
				input[row * 98 + 49 + i * 7 + j] = HostFloatToBf16(values[i]);
			}
	output[0] = output[148] = 0xa5a5u;
	assert(NormSkl2_lm_clamped_up_gate_pdl(3u, 1u, 1u, 0u, 1u, 0, input, output + 1, 49u, 10.0f) == SPARK_GPU_SUCCESS);
	for (row = 0; row < 3; row++)
		for (i = 0; i < 7; i++)
			for (j = 0; j < 7; j++)
			{
				gate = fminf(values[i], 10.0f);
				up = fmaxf(-10.0f, fminf(values[j], 10.0f));
				expected = HostBf16ToFloat(HostFloatToBf16((float)(gate / (1.0 + exp(-(double)gate)) * up)));
				actual = HostBf16ToFloat(output[1 + row * 49 + i * 7 + j]);
				if ( fabsf(actual - expected) > fabsf(expected) * 0.008f + 1e-12f )
					return(1);
			}
	assert(output[0] == 0xa5a5u && output[148] == 0xa5a5u);
	puts("PASS clamped up-gate: signs, bounds, unclamped negative gate, three rows and output guards");
	return(0);
}
'''
    with tempfile.TemporaryDirectory() as directory:
        source = pathlib.Path(directory) / 'probe.c'
        binary = pathlib.Path(directory) / 'probe'
        source.write_text(source_text)
        compile_host_c(source, binary)
        subprocess.run([str(binary)], check=True, timeout=15)


if __name__ == '__main__':
    main()
