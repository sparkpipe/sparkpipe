#!/usr/bin/env python3
import glob, json, os, re, struct, subprocess, sys, tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TOOL = ROOT / "build" / "metal_stage_run"
PACK = ROOT / "build" / "sparkpipe_pack"

MSR_STUB_C = r'''
#include <assert.h>
#define main MsrToolMain
#include "tools/metal_stage_run.c"
#undef main

struct SparkDeviceStageRunner { SparkDeviceStageRunnerConfig cfg; };
static const SparkStageRunnerModelInterface kMockM = { .weightd_model = "qwen3.8-27b" };
__MODEL_STUBS__
static float g_logits[512];
static float g_lp[64];
static uint32_t g_arg[16] = { 3u, 4u, 5u, 6u };

SparkStatus SparkDeviceStageRunnerOpen(SparkDeviceStageRunner **out, const SparkDeviceStageRunnerConfig *c) {
    assert(c && c->max_rows > 0u && c->head_rows > 0u && c->head_rows <= c->max_rows);
    SparkDeviceStageRunner *r = (SparkDeviceStageRunner *)calloc(1u, sizeof(*r));
    r->cfg = *c; *out = r; return SPARK_STATUS_OK;
}
void SparkDeviceStageRunnerClose(SparkDeviceStageRunner *r) { free(r); }
SparkStatus SparkDeviceRunnerInfoGet(const SparkDeviceStageRunner *r, SparkDeviceStageRunnerInfo *i) {
    (void)r; memset(i, 0, sizeof(*i)); snprintf(i->device, sizeof(i->device), "mock"); snprintf(i->target, sizeof(i->target), "cpu"); i->vocab = 8u; i->layers = 2u;
    return SPARK_STATUS_OK;
}
SparkStatus SparkDeviceRunnerResetSeq(SparkDeviceStageRunner *r, uint32_t s) {
    assert(r && s < r->cfg.sequences); return SPARK_STATUS_OK;
}
uint64_t SparkDeviceRunnerDecodeBytes(const SparkDeviceStageRunner *r, uint32_t c) { (void)r; return c * 64ull; }
SparkStatus SparkDeviceRunnerKeepRows(SparkDeviceStageRunner *r, const uint32_t *k, uint32_t s) {
    (void)r; (void)k; (void)s; return SPARK_STATUS_OK;
}
SparkStatus SparkDeviceRunnerKeepPath(SparkDeviceStageRunner *r, const uint32_t *p, const uint32_t *b, uint32_t s) {
    (void)r; (void)p; (void)b; (void)s; return SPARK_STATUS_OK;
}
SparkStatus SparkDeviceAllocate(SparkDeviceBuffer *o, SparkDeviceSpace sp, uint64_t b, const char *ow) {
    (void)sp; (void)ow; memset(o, 0, sizeof(*o)); o->host = calloc(1u, b ? b : 1u); o->bytes = b; return SPARK_STATUS_OK;
}
SparkStatus SparkDeviceFree(SparkDeviceBuffer *o) { if (o) { free(o->host); memset(o, 0, sizeof(*o)); } return SPARK_STATUS_OK; }
SparkStatus SparkDeviceCollectiveTb5Create(SparkDeviceCollective *c, uint32_t d, uint32_t r, const char *const *h, uint16_t p) {
    (void)c; (void)d; (void)r; (void)h; (void)p; return SPARK_STATUS_OK;
}
void SparkDeviceCollectiveTb5Destroy(SparkDeviceCollective *c) { (void)c; }
SparkStatus SparkDeviceStageRunnerStep(SparkDeviceStageRunner *r, const SparkDeviceStageRunnerBatch *b, SparkDeviceStageRunnerResult *res) {
    assert(r && b && b->rows > 0u && b->rows <= r->cfg.max_rows && b->head_rows <= r->cfg.head_rows);
    for (uint32_t i = 0u; i < b->rows; i++) assert(b->sequence_of_row[i] < r->cfg.sequences);
    if (b->rows == 2u && b->sequence_of_row[0] == 0u && b->sequence_of_row[1] == 1u)
        assert(b->positions[0] >= 2u);
    memset(res, 0, sizeof(*res));
    res->logits = g_logits; res->logit_stride = 8u; res->logprob = g_lp; res->argmax = g_arg;
    return SPARK_STATUS_OK;
}
'''
MSR_MAIN_C = r'''
int main(int argc, char **argv) {
    MsrArena ar = { 0 };
    void *z0 = msr_arena_take(&ar, 0u, sizeof(float));
    void *z1 = msr_arena_take(&ar, 0u, sizeof(uint32_t));
    assert(z0 != 0 && z1 != 0 && z0 != z1);
    assert(msr_arena_take(&ar, 1u, 0u) == 0 && msr_arena_take(0, 1u, 4u) == 0);
    msr_arena_destroy(&ar);
    return MsrToolMain(argc, argv);
}
'''

def build_msr_harness(work: Path) -> Path:
    hdr = (ROOT / "tools" / "metal_stage_run_session.h").read_text()
    stubs = []
    for m in re.findall(r"\b(Spark\w+DeviceStageModel)\b", hdr):
        stubs.append(f"const SparkStageRunnerModelInterface *{m}(void) {{ return &kMockM; }}")
    for m in re.findall(r"\b(Spark\w+DeviceStageModelAt)\b", hdr):
        stubs.append(f"const SparkStageRunnerModelInterface *{m}(uint32_t t) {{ (void)t; return &kMockM; }}")
    c_file = work / "msr_harness.c"
    c_file.write_text(MSR_STUB_C.replace("__MODEL_STUBS__", "\n".join(sorted(set(stubs)))) + MSR_MAIN_C)
    exe = work / "msr_harness"
    cc = os.environ.get("CC", "cc")
    incs = ["-I.", "-Iinclude", "-Isrc"] + [f"-I{p}" for p in glob.glob(str(ROOT / "model-families/*/include"))]
    srcs = [str(c_file), "tools/token_prompts.c", "src/spark_speculation_lookup_draft.c",
            "src/spark_speculation_frame.c", "src/spark_speculation_tree_frame.c",
            "src/spark_status.c", "src/spark_io.c", "runtime/filesystem.c", "runtime/json.c"]
    subprocess.run([cc, "-std=c11", "-D_POSIX_C_SOURCE=200809L", "-D_GNU_SOURCE", "-O1", "-g", "-Wall", "-Wextra", "-Werror",
                    "-fsanitize=address,undefined", *incs, *srcs, "-lm", "-o", str(exe)],
                   cwd=str(ROOT), check=True)
    return exe

def write_st(path: Path, tensors: dict) -> None:
    hdr, chunks, off = {}, [], 0
    for k in sorted(tensors):
        dt, sh, raw = tensors[k]
        hdr[k] = {"dtype": dt, "shape": sh, "data_offsets": [off, off + len(raw)]}
        chunks.append(raw); off += len(raw)
    hb = json.dumps(hdr, separators=(",", ":")).encode()
    hb += b" " * ((8 - len(hb) % 8) % 8)
    with open(path, "wb") as fp:
        fp.write(struct.pack("<Q", len(hb)) + hb + b"".join(chunks))

def test_w12_b1(work: Path) -> None:
    exe = build_msr_harness(work)
    p1 = work / "p1.json"; p2 = work / "p2.json"; sp = work / "sp.json"; out = work / "out_msr"
    p1.write_text(json.dumps({"prompts": [{"name": "one_tok", "prompt_token_ids": [7]}]}))
    p2.write_text(json.dumps({"prompts": [
        {"name": "pa", "prompt_token_ids": [1, 2, 3]},
        {"name": "pb", "prompt_token_ids": [4, 5]},
    ]}))
    sp.write_text(json.dumps({"prompts": [{"name": "short", "prompt_token_ids": list(range(1, 11))}]}))
    for args in [
        ["--model", "qwen3.8-27b", "--pack", "mock.sp", "--prompts", str(p1), "--mode", "teacher", "--out", str(out)],
        ["--model", "qwen3.8-27b", "--pack", "mock.sp", "--prompts", str(p2), "--mode", "greedy", "--new-tokens", "0", "--out", str(out)],
        ["--model", "qwen3.8-27b", "--pack", "mock.sp", "--prompts", str(p2), "--mode", "pairs", "--prefill-rows", "1", "--new-tokens", "0", "--out", str(out)],
        ["--model", "qwen3.8-27b", "--pack", "mock.sp", "--prompts", str(p2), "--mode", "pairs", "--prefill-rows", "1", "--new-tokens", "3", "--out", str(out)],
    ]:
        r = subprocess.run([str(exe), *args], capture_output=True, text=True, timeout=60)
        assert r.returncode == 0, (args, r.returncode, r.stderr)
    t_doc = json.loads((out / "one_tok.metal.json").read_text())
    assert t_doc["positions"] == 0 and t_doc["target_logprob"] == [] and t_doc["argmax"] == []
    p_doc = json.loads((out / "pairs.metal.json").read_text())
    assert p_doc["new_tokens"] == 3 and len(p_doc["prompts"]) == 2 and len(p_doc["prompts"][0]["generated"]) == 3
    r_bad = subprocess.run([str(exe), "--model", "qwen3.8-27b", "--pack", "mock.sp", "--prompts", str(p2),
                            "--spec-prompts", str(sp), "--mode", "spec", "--out", str(out), "--prefill-rows", "32"],
                           capture_output=True, text=True, timeout=60)
    assert r_bad.returncode != 0 and "--prefill-rows must be at least 64" in r_bad.stderr
    print("PASS W12-B1: msr_arena_take(count=0), 1-token RunTeacher, --new-tokens 0, and --mode pairs --prefill-rows 1 ASan+UBSan")

def test_w12_b2(work: Path) -> None:
    pack_bin = PACK
    if not pack_bin.exists():
        subprocess.run(["make", "-j8", "build/sparkpipe_pack"], cwd=str(ROOT), check=True)
    src = work / "ergo_ckpt"; src.mkdir()
    write_st(src / "model.safetensors", {
        "tok_embeddings.weight": ("F32", [64, 4], struct.pack("<256f", *[float(i) for i in range(256)])),
        "norm.weight": ("F32", [4], struct.pack("<4f", 1.0, 1.0, 1.0, 1.0)),
        "output.weight": ("BF16", [64, 4], b"\x80\x3f" * 256),
        "layers.0.attention_norm.weight": ("F32", [4], struct.pack("<4f", 1.0, 1.0, 1.0, 1.0)),
        "layers.0.attention.wqkv.weight": ("BF16", [64, 4], b"\x80\x3f" * 256),
        "layers.0.attention.wo.weight": ("BF16", [4, 64], b"\x80\x3f" * 256),
        "layers.0.feed_forward.gate_kernel": ("BF16", [4, 256], b"\x80\x3f" * 1024),
        "layers.0.feed_forward.up_proj": ("U8", [256, 8, 2], bytes([0x11]) * 4096),
        "layers.0.feed_forward.up_proj_scale": ("U8", [256, 8, 1], bytes([127]) * 2048),
    })
    o4 = work / "out_tp4"; o4.mkdir()
    for rk in (0, 1, 3):
        (o4 / f"ergo.mxfp4.tp4.rank{rk}.sp").write_bytes(f"SENTINEL_{rk}".encode())
    subprocess.run([str(pack_bin), "pack-ergo", "--source", str(src), "--out", str(o4), "--tp", "4", "--rank", "2"], check=True)
    for rk in (0, 1, 3):
        assert (o4 / f"ergo.mxfp4.tp4.rank{rk}.sp").read_bytes() == f"SENTINEL_{rk}".encode()
    assert list(o4.glob("*.payload")) == []
    subprocess.run([str(pack_bin), "verify", str(o4 / "ergo.mxfp4.tp4.rank2.sp")], check=True)
    for tp, rk in ((32, 17), (64, 63)):
        ot = work / f"out_tp{tp}"
        subprocess.run([str(pack_bin), "pack-ergo", "--source", str(src), "--out", str(ot), "--tp", str(tp), "--rank", str(rk)], check=True)
        sp_files = sorted(p.name for p in ot.glob("*.sp"))
        assert sp_files == [f"ergo.mxfp4.tp{tp}.rank{rk}.sp"], sp_files
        assert all(f".rank{rk}.sp" in p.name for p in ot.iterdir())
        subprocess.run([str(pack_bin), "verify", str(ot / sp_files[0])], check=True)
    for bad in (["--tp", "128"], ["--tp", "3"], ["--tp", "64", "--rank", "64"]):
        rb = subprocess.run([str(pack_bin), "pack-ergo", "--source", str(src), "--out", str(work / "bad"), *bad], capture_output=True)
        assert rb.returncode == 2
    print("PASS W12-B2: SpCmdPackErgo --rank R isolation (0 clobbered siblings) and sp_pack_tp_ok --tp 32|64")

def main() -> int:
    with tempfile.TemporaryDirectory() as td:
        work = Path(td)
        test_w12_b1(work)
        test_w12_b2(work)
    return 0

if __name__ == "__main__":
    sys.exit(main())
