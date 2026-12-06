#!/usr/bin/env python3
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUNNER = ROOT / "inference" / "runner" / "stage_runner.c"
MODEL = ROOT / "model-families" / "k3" / "source" / "k3_stage.h"
SLICE = ROOT / "model-families" / "k3" / "source" / "slice.h"
ADAPTER = ROOT / "inference" / "runner" / "stage_serving_adapter.c"


def body(text, name):
    match = re.search(r"^[A-Za-z][^\n;]*\b" + name + r"\([^;{]*\)\s*\{", text, re.M)
    if match is None:
        return ""
    depth, cursor = 1, match.end()
    while cursor < len(text) and depth:
        if text[cursor] == "{":
            depth += 1
        elif text[cursor] == "}":
            depth -= 1
        cursor += 1
    return text[match.end():cursor]


GPU = r"(?:cuda|SparkGpu)"


def first(text, call):
    found = [index for index in (text.find("cuda" + call), text.find("SparkGpu" + call)) if index >= 0]
    return min(found) if found else -1


def statements_calling(text, call):
    return [m.group(0) for m in re.finditer(r"(?m)^\s*" + call + r"\(", text)]


def check_runner(failures):
    text = RUNNER.read_text()
    model = MODEL.read_text()
    for source, name in ((text, "StageRunnerCopy"), (model, "K3RunnerCopy")):
        copy = body(source, name)
        if not re.search(GPU + r"MemcpyAsync\(destination,\s*source,[^;]*stream\)", copy) or \
                not re.search(r"return " + GPU + r"StreamSynchronize\(stream\);", copy):
            failures.append(f"{name} is not an execution-stream copy followed by a "
                            "sync of that stream; residentd's stream is non-blocking, so a "
                            "legacy-stream copy races the step kernels")
    acquire = body(text, "StageRunnerExpertWeightsService")
    outside = text.replace(acquire, "") + model
    if re.search(r"\b" + GPU + r"Memcpy\(", outside):
        failures.append("a legacy-stream cudaMemcpy appears outside the expert route "
                        "readback; stage inputs, index buffers, collective staging and "
                        "outputs go through the stream-ordered copy")
    sync = first(acquire, "StreamSynchronize(state->stream)")
    readback = first(acquire, "Memcpy(")
    if readback >= 0 and (sync < 0 or sync > readback):
        failures.append("the expert route readback does not follow a sync of the "
                        "execution stream, so it can read stale group offsets")
    if statements_calling(text, "SparkTpDeviceCollectiveEnqueue") or statements_calling(model, "SparkTpDeviceCollective"):
        failures.append("a device-collective enqueue result is discarded, or the model "
                        "calls the device collective instead of the runner's round service")
    apply = body(model, "K3RunnerTpApply")
    if not apply or statements_calling(apply, GPU + "MemcpyAsync"):
        failures.append("the device-collective apply step discards a copy result; "
                        "a failed gate_up or shared copy must fail the step")
    copies = apply.count("cudaMemcpyAsync(") + apply.count("SparkGpuMemcpyAsync(")
    if copies == 0 or apply.count("SPARK_STATUS_IO_ERROR") < copies:
        failures.append("a device-collective apply copy does not record its failure")
    registered = set(re.findall(r"completion_function\s*=\s*(\w+);", text))
    for name in re.findall(r"^static void (\w+)\([^)]*\)\s*\{", text, re.M):
        if "completion->status" in body(text, name) and name not in registered:
            failures.append(f"{name} reads a collective completion status but is "
                            f"never registered as a completion function, so the "
                            f"check is dead")
    if "SparkTpCollective" in (text + model).replace("SparkTpDeviceCollective", ""):
        failures.append("the runner still reaches the removed host TCP collective")
    layer = body(model, "K3RunnerLayerCollective")
    if layer.count("K3ModelFail(state)") < 4:
        failures.append("a tensor-parallel layer reduce without its device collective does not fail the step")
    prefetch = body(SLICE.read_text(), "K3CtxPrefetchRound")
    if not prefetch or "K3_COLLECTIVE_BEGIN" in prefetch or "K3_COLLECTIVE_FINISH" in prefetch or "EventRecord" in prefetch:
        failures.append("K3CtxPrefetchRound splits the layer collective or records stream events, disabling static NVRM graph caching and fused allreduce epilogues")
    submit = body(text, "StageRunnerSubmitBody")
    begin = submit.find("StageRunnerChainBegin(state, dispatch->request_id)")
    first_work = min(i for i in (first(submit, "MemcpyAsync(state->token_ids_device"), submit.find("StageRunnerStageInput(")) if i >= 0)
    if begin < 0 or begin > first_work:
        failures.append("the step does not key its device-collective chain before "
                        "its first collective; an unkeyed chain exhausts the "
                        "rebase budget after a few steps")
    if "StageRunnerChainEnd(state, stream)" not in submit:
        failures.append("the step does not end its device-collective chain")
    take = submit.find("StageRunnerTakeFailure(state)")
    end = submit.find("StageRunnerChainEnd(state, stream)")
    if take < 0 or end < 0 or take > end:
        failures.append("the step does not report a failed copy or collective "
                        "before it completes")
    chain = body(text, "StageRunnerChainBegin")
    if ("SparkTpDeviceCollectiveChainKey(&state->device_collective, request_id)" not in chain
            and "SparkTpDeviceCollectiveChainKeyQueue(&state->device_collective, request_id," not in chain):
        failures.append("StageRunnerChainBegin does not key the device collective with the whole request id")
    if "CHAIN_ID_MASK" in chain:
        failures.append("StageRunnerChainBegin masks the request id; a wave's epoch rises with the whole id "
                        "and a masked id falls back after 16.7 million waves")
    if "device_collective_wide" in text + model:
        failures.append("the runner still opens a second mesh band; every "
                        "collective runs on the lane's first band")
    seed = body(text, "StageRunnerSeedIndices")
    if not re.search(r"resident_sequence_capacity > configuration->max_active_sequence_count\s*\)"
                     r"[^}]*(?:return |SPARK_FAIL\()SPARK_STATUS_INVALID_ARGUMENT", seed, re.S):
        failures.append("the runner accepts more resident sequences than it has "
                        "recurrent state slots")


def check_adapter(failures):
    adapter = ADAPTER.read_text()
    copy_inputs = body(adapter, "StageServingCopyInputs")
    submit = body(adapter, "StageServingSubmit")
    device = re.findall(r"\{ &state->(\w+_device), &state->\w+_host,", copy_inputs)
    if not device or not re.search(r"if \( SparkDeviceCopy\(queue, [^;]*\) != SPARK_STATUS_OK \)", copy_inputs):
        failures.append("the adapter's device index copies are not checked")
    if "queue = SparkStageRunnerQueue(&state->runner);" not in submit or "StageServingCopyInputs(state, queue, " not in submit:
        failures.append("the adapter's index copies do not run on the runner's queue, the queue the step kernels run on")
    if re.search(r"\(void\)SparkDeviceCopy\(", adapter):
        failures.append("the adapter discards a copy result")
    emits = re.findall(r"if \(([^\n]*)\)\s*\n\s*StageServingTapEmit\(", adapter)
    if not emits or any("SPARK_STAGE_RUNNER_DISPATCH_FLAG_DEFER) == 0u" not in guard for guard in emits):
        failures.append("a deferred prefill wave emits drafter taps, but its rows have not "
                        "run and the tap rows hold an earlier wave's hidden states")


def main():
    failures = []
    check_runner(failures)
    check_adapter(failures)
    for failure in failures:
        print(f"  FAIL {failure}")
    if failures:
        print(f"\nFAIL ({len(failures)})")
        return 1
    print("K3 stage copies run on the execution stream and sync before use; a "
          "failed copy or collective fails the step; each step keys and ends its "
          "device-collective chain; the runner refuses more resident sequences than recurrent state slots; "
          "deferred prefill waves emit no drafter taps")
    return 0


if __name__ == "__main__":
    sys.exit(main())
