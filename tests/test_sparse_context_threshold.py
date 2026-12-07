#!/usr/bin/env python3
import os
import pathlib
import subprocess
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[1]
CC = os.environ.get("CC", "cc")

HARNESS = r'''
#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#define SparkTpLaunchMeshGuard probe_SparkTpLaunchMeshGuard
#define SparkTpLaunchMeshCopyDown probe_SparkTpLaunchMeshCopyDown
#define SparkTpLaunchMeshPublish probe_SparkTpLaunchMeshPublish
#define SparkTpLaunchMeshSeqPad probe_SparkTpLaunchMeshSeqPad
#define SparkTpLaunchMeshWait probe_SparkTpLaunchMeshWait
#define SparkTpLaunchMeshTree probe_SparkTpLaunchMeshTree
#define SparkTpLaunchMeshRoundLoop probe_SparkTpLaunchMeshRoundLoop
#define SparkTpLaunchMeshHardware probe_SparkTpLaunchMeshHardware
#define SparkTpMeshHardwarePrepare probe_SparkTpMeshHardwarePrepare
#include "inference/runner/stage_runner.c"

static uint32_t DummyGraphKey(void *model, const SparkStageRunnerStep *step) {
    (void)model;
    return step->rows == step->sequences ? 1u : 2u;
}

int main(void) {
    SparkStageRunnerState st;
    SparkStageRunner runner;
    SparkStageRunnerModelInterface iface;
    SparkStageRunnerDispatch d;
    SparkStageRunnerStep out;
    memset(&st, 0, sizeof(st));
    memset(&runner, 0, sizeof(runner));
    memset(&iface, 0, sizeof(iface));
    iface.graph_key = DummyGraphKey;
    st.model_interface = &iface;
    st.max_context = 131072u;
    st.geometry.sparse_context_threshold = 2048u;

    uint32_t pos_short[4] = { 10u, 255u, 2047u, 100u };
    memset(&d, 0, sizeof(d));
    d.active_sequence_count = 4u;
    d.host_positions = pos_short;
    StageRunnerModelStep(&st, &runner, &d, 4u, &out);
    assert(out.context == 2048u);

    uint32_t pos_over[4] = { 10u, 255u, 2048u, 100u };
    d.host_positions = pos_over;
    StageRunnerModelStep(&st, &runner, &d, 4u, &out);
    assert(out.context == 131072u);

    uint32_t pos_chain[2] = { 2044u, 100u };
    d.active_sequence_count = 2u;
    d.host_positions = pos_chain;
    d.chain_steps = 4u;
    StageRunnerModelStep(&st, &runner, &d, 2u, &out);
    assert(out.context == 2048u);

    d.chain_steps = 5u;
    StageRunnerModelStep(&st, &runner, &d, 2u, &out);
    assert(out.context == 131072u);

    uint32_t pos_tree[3] = { 2040u, 2041u, 2042u };
    uint32_t slots_ok[3] = { 2040u, 2045u, 2047u };
    uint32_t slots_over[3] = { 2040u, 2045u, 2048u };
    d.active_sequence_count = 1u;
    d.chain_steps = 1u;
    d.tree = 1u;
    d.host_positions = pos_tree;
    d.host_slots = slots_ok;
    StageRunnerModelStep(&st, &runner, &d, 3u, &out);
    assert(out.context == 2048u);

    d.host_slots = slots_over;
    StageRunnerModelStep(&st, &runner, &d, 3u, &out);
    assert(out.context == 131072u);

    d.tree = 0u;
    d.host_positions = pos_short;
    st.geometry.sparse_context_threshold = 0u;
    StageRunnerModelStep(&st, &runner, &d, 4u, &out);
    assert(out.context == 131072u);

    st.max_context = 1024u;
    st.geometry.sparse_context_threshold = 2048u;
    StageRunnerModelStep(&st, &runner, &d, 4u, &out);
    assert(out.context == 1024u);

    printf("PASS test_sparse_context_threshold: all 8 StageRunnerModelStep boundary cases passed\n");
    return 0;
}
'''

def main() -> int:
    with tempfile.TemporaryDirectory(prefix="spark-sparse-ctx-") as td:
        src = pathlib.Path(td) / "probe.c"
        exe = pathlib.Path(td) / "probe"
        src.write_text(HARNESS, encoding="utf-8")
        cmd = [
            CC, "-std=c11", "-O1", "-g", "-Wall", "-Wextra", "-Werror",
            "-D_GNU_SOURCE",
            f"-I{ROOT}", f"-I{ROOT / 'include'}", f"-I{ROOT / 'src'}",
            f"-I{ROOT / 'build'}", f"-I{ROOT / 'tests' / 'cuda_stub'}",
            f"-I{ROOT / 'model-families' / 'common' / 'include'}",
            str(src),
            str(ROOT / "runtime" / "device" / "device.c"),
            str(ROOT / "runtime" / "device" / "program.c"),
            str(ROOT / "tests" / "cuda_stub" / "device_stub.c"),
            str(ROOT / "tests" / "cuda_stub" / "cuda_runtime_stub.c"),
            str(ROOT / "build" / "libsparkpipe_model_common.a"),
            str(ROOT / "build" / "libsparkpipe_runtime.a"),
            str(ROOT / "build" / "libsparkpipe_core.a"),
            "-ldl", "-lm", "-pthread",
            "-o", str(exe),
        ]
        subprocess.run(cmd, cwd=str(ROOT), check=True)
        subprocess.run([str(exe)], cwd=str(ROOT), check=True)
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
