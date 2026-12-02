#!/usr/bin/env python3
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from host_c_compiler import compile_host_c

ROOT = Path(__file__).resolve().parents[1]

PROGRAM = r"""
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "sparkpipe/spark_motif_family.h"

#define MAX_TRACE 1024u

static char trace_lines[MAX_TRACE][32];
static uint32_t trace_count = 0u;
static uint32_t fail_at = UINT32_MAX;

typedef struct RecorderState
{
	uint32_t unused;
} RecorderState;

typedef struct RecorderFrame
{
	uint32_t calls;
} RecorderFrame;

static SparkStatus Note(const char *name, int layer)
{
	if ( trace_count < MAX_TRACE )
	{
		if ( layer < 0 )
			snprintf(trace_lines[trace_count], sizeof(trace_lines[trace_count]), "%s", name);
		else
			snprintf(trace_lines[trace_count], sizeof(trace_lines[trace_count]), "%s %d", name, layer);
	}
	return trace_count++ == fail_at ? SPARK_STATUS_IO_ERROR : SPARK_STATUS_OK;
}

static SparkStatus MotifScheduleBegin(RecorderState *state, const SparkStageRunnerStep *step, void *queue, RecorderFrame *frame)
{
	SparkStatus status;
	(void)state; (void)step; (void)queue;
	frame->calls = 0u;
	status = Note("begin", -1);
	if ( status == SPARK_STATUS_OK )
		status = Note("hyper-begin", -1);
	return status;
}

static SparkStatus RecorderHyperNorm(uint32_t layer, MotifPart part)
{
	return Note(part == MOTIF_ATTENTION_PART ? "norm-attn" : "norm-ffn", (int)layer);
}

static SparkStatus RecorderHyperPost(uint32_t layer, MotifPart part)
{
	return Note(part == MOTIF_ATTENTION_PART ? "post-attn" : "post-ffn", (int)layer);
}

static SparkStatus MotifScheduleLayer(RecorderState *state, RecorderFrame *frame, uint32_t layer)
{
	SparkStatus status;
	(void)state; (void)frame;
	(void)Note("bind", (int)layer);
	status = RecorderHyperNorm(layer, MOTIF_ATTENTION_PART);
	if ( status == SPARK_STATUS_OK )
		status = MOTIF_LAYER_IS_WINDOW(layer) ? Note("window", (int)layer) : Note("full", (int)layer);
	if ( status == SPARK_STATUS_OK )
		status = Note("all-reduce", -1);
	if ( status == SPARK_STATUS_OK )
		status = RecorderHyperPost(layer, MOTIF_ATTENTION_PART);
	if ( status == SPARK_STATUS_OK )
		status = RecorderHyperNorm(layer, MOTIF_FFN_PART);
	if ( status == SPARK_STATUS_OK )
		status = MOTIF_LAYER_IS_ROUTED(layer) ? Note("routed", (int)layer) : Note("dense", (int)layer);
	if ( status == SPARK_STATUS_OK )
		status = Note("all-reduce", -1);
	if ( status == SPARK_STATUS_OK )
		status = RecorderHyperPost(layer, MOTIF_FFN_PART);
	return status;
}

static SparkStatus MotifScheduleEnd(RecorderState *state, RecorderFrame *frame, SparkStatus status)
{
	(void)state; (void)frame;
	return status == SPARK_STATUS_OK ? Note("hyper-end", -1) : status;
}

static SparkStatus MotifScheduleStep(RecorderState *state, const SparkStageRunnerStep *step, void *queue)
{
	RecorderFrame frame;
	SparkStatus status = MotifScheduleBegin(state, step, queue, &frame);
	uint32_t layer;
	if ( status != SPARK_STATUS_OK )
		return status;
	for ( layer = 0u; status == SPARK_STATUS_OK && layer < SPARK_MOTIF_MODEL_LAYER_COUNT; ++layer )
		status = MotifScheduleLayer(state, &frame, layer);
	return MotifScheduleEnd(state, &frame, status);
}

int main(int argc, char **argv)
{
	RecorderState state;
	SparkStageRunnerStep step;
	SparkStatus status;
	uint32_t i;
	memset(&state, 0, sizeof(state));
	memset(&step, 0, sizeof(step));
	if ( argc > 1 )
		fail_at = (uint32_t)strtoul(argv[1], 0, 10);
	status = MotifScheduleStep(&state, &step, 0);
	printf("status %d\n", (int)status);
	for ( i = 0u; i < trace_count && i < MAX_TRACE; ++i )
		printf("%s\n", trace_lines[i]);
	return 0;
}
"""


class MotifScheduleTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.directory = tempfile.TemporaryDirectory()
        source = Path(cls.directory.name) / "schedule.c"
        source.write_text(PROGRAM)
        cls.binary = Path(cls.directory.name) / "schedule"
        compile_host_c(
            source,
            cls.binary,
            include_dirs=(ROOT / "model-families" / "motif" / "include",),
            extra_flags=("-Wall", "-Wextra", "-Werror"),
            link_emu=False,
            skl2_headers=(),
        )

    @classmethod
    def tearDownClass(cls):
        cls.directory.cleanup()

    def run_schedule(self, fail_at=None):
        arguments = [str(self.binary)] + ([str(fail_at)] if fail_at is not None else [])
        lines = subprocess.run(arguments, capture_output=True, text=True, check=True).stdout.splitlines()
        return int(lines[0].split()[1]), lines[1:]

    def test_layer_order_and_kinds(self):
        status, trace = self.run_schedule()
        self.assertEqual(status, 0)
        self.assertEqual(trace[:2], ["begin", "hyper-begin"])
        self.assertEqual(trace[-1], "hyper-end")
        body = trace[2:-1]
        self.assertEqual(len(body), 53 * 9)
        for layer in range(53):
            ops = body[layer * 9:(layer + 1) * 9]
            attention = "full" if layer % 4 == 0 else "window"
            mlp = "dense" if layer < 2 else "routed"
            self.assertEqual(ops, [f"bind {layer}", f"norm-attn {layer}", f"{attention} {layer}", "all-reduce", f"post-attn {layer}",
                                   f"norm-ffn {layer}", f"{mlp} {layer}", "all-reduce", f"post-ffn {layer}"], layer)

    def test_full_layers_are_every_fourth(self):
        _, trace = self.run_schedule()
        self.assertEqual([int(line.split()[1]) for line in trace if line.startswith("full ")], list(range(0, 53, 4)))

    def test_a_failure_stops_the_step(self):
        _, healthy = self.run_schedule()
        failing = healthy.index("window 1")
        status, trace = self.run_schedule(failing)
        self.assertNotEqual(status, 0)
        self.assertEqual(trace[-1], "window 1")
        self.assertNotIn("hyper-end", trace)


if __name__ == "__main__":
    sys.exit(unittest.main())
