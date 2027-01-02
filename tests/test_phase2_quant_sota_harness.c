#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif

#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <unistd.h>

#include "../tools/sparkpipe_sota_harness.h"

static void write_file_bytes(const char *path, const void *data, size_t len)
{
    FILE *fp = fopen(path, "wb");
    assert(fp != NULL);
    assert(fwrite(data, 1u, len, fp) == len);
    fclose(fp);
}

static void check_cmd_contains(const char *cmd, const char *needle)
{
    FILE *fp = popen(cmd, "r");
    assert(fp != NULL);
    char buf[4096];
    bool found = false;
    while (fgets(buf, (int)sizeof(buf), fp) != NULL) {
        if (strstr(buf, needle) != NULL) {
            found = true;
        }
    }
    int status = pclose(fp);
    assert(WIFEXITED(status) && WEXITSTATUS(status) == 0);
    assert(found);
}

static void test_quant_matrix_and_aliases(const SparkJsonDocument *doc)
{
    static const char *const k_models[5] = {
        "deepseek-v4.1-flash", "glm-5.4", "ling-3.3-flash", "river-decider-v0", "river-1-base"
    };
    static const char *const k_tiers[4] = { "NVFP4", "FP8", "L12p1", "BF16" };
    int32_t root = SparkJsonGetRootToken(doc);
    int32_t models = SparkJsonFindObjectMember(doc, root, "models");
    int32_t pending = SparkJsonFindObjectMember(doc, root, "pending_open_weights");
    for (uint32_t i = 0u; i < 5u; ++i) {
        int32_t entry = SparkJsonFindObjectMember(doc, models, k_models[i]);
        bool open_w = false;
        assert(entry >= 0);
        assert(SparkJsonGetBoolean(doc, SparkJsonFindObjectMember(doc, entry, "open_weights_available"), &open_w) == SPARK_STATUS_OK);
        assert(open_w);
        for (uint32_t t = 0u; t < 4u; ++t) {
            double b1 = 0.0;
            assert(spark_sota_lookup_b1(doc, k_models[i], k_tiers[t], "cuda", &b1) == 0 && b1 > 0.0);
            assert(spark_sota_lookup_b1(doc, k_models[i], k_tiers[t], "metal", &b1) == 0 && b1 > 0.0);
        }
    }
    bool nd_r1 = false;
    bool nd_rd = true;
    int32_t r1 = SparkJsonFindObjectMember(doc, models, "river-1-base");
    int32_t rd = SparkJsonFindObjectMember(doc, models, "river-decider-v0");
    assert(SparkJsonGetBoolean(doc, SparkJsonFindObjectMember(doc, r1, "no_distill_centaur"), &nd_r1) == SPARK_STATUS_OK && nd_r1);
    assert(SparkJsonGetBoolean(doc, SparkJsonFindObjectMember(doc, rd, "no_distill_centaur"), &nd_rd) == SPARK_STATUS_OK && !nd_rd);
    int32_t kimi = SparkJsonFindObjectMember(doc, pending, "kimi-3.2-flash");
    bool kimi_open = true;
    assert(kimi >= 0 && SparkJsonFindObjectMember(doc, models, "kimi-3.2-flash") < 0);
    assert(SparkJsonGetBoolean(doc, SparkJsonFindObjectMember(doc, kimi, "open_weights_available"), &kimi_open) == SPARK_STATUS_OK && !kimi_open);
    char buf[128];
    assert(spark_sota_build_endpoint("127.0.0.1", 8933u, "/v1/models", buf, sizeof(buf)) == 0);
    assert(spark_sota_has_suffix(buf, ":8933/v1/models"));
    assert(spark_sota_resolve_live_id(doc, "glm-5.4", "NVFP4", buf, sizeof(buf)) == 0 && strcmp(buf, "glm-5.4") == 0);
    assert(spark_sota_resolve_live_id(doc, "glm-5.4", "FP8", buf, sizeof(buf)) == 0 && strcmp(buf, "glm-5.4-fp8") == 0);
    assert(spark_sota_resolve_live_id(doc, "glm-5.4", "L12p1", buf, sizeof(buf)) == 0 && strcmp(buf, "glm-5.4-l12p1") == 0);
    assert(spark_sota_resolve_live_id(doc, "glm-5.4", "BF16", buf, sizeof(buf)) == 0 && strcmp(buf, "glm-5.4-bf16") == 0);
    assert(spark_sota_resolve_live_id(doc, "ling-3.3-flash", "FP8", buf, sizeof(buf)) == 0 && strcmp(buf, "ling-3.3-flash") == 0);
    assert(spark_sota_resolve_live_id(doc, "river-decider-v0", "FP8", buf, sizeof(buf)) == 0 && strcmp(buf, "river-decider-v0") == 0);
}

static int32_t eval_gate(const SparkJsonDocument *doc, const char *m, const char *q,
    const char *b, double v, SparkSotaReceipt *r)
{
    SparkSotaGateInput in = { m, q, b, "local:8933", v, true };
    return spark_sota_evaluate_gate(doc, &in, r);
}

static void test_sota_gate_and_fail_closed(const SparkJsonDocument *doc)
{
    SparkSotaReceipt rec;
    assert(eval_gate(doc, "glm-5.4", "NVFP4", "cuda", 86.5, &rec) == 0);
    assert(rec.passes_plus10_gate && rec.delta_pct >= 10.0);
    assert(eval_gate(doc, "ling-3.3-flash", "FP8", "cuda", 99.0, &rec) == 0);
    assert(!rec.passes_plus10_gate);
    assert(eval_gate(doc, "river-decider-v0", "NVFP4", "metal", 55.5, &rec) == 0);
    assert(rec.passes_plus10_gate && rec.delta_pct >= 10.0);
    assert(eval_gate(doc, "river-decider-v0", "FP8", "metal", 30.87, &rec) == 0);
    assert(rec.passes_plus10_gate);
    assert(eval_gate(doc, "kimi-3.2-flash", "NVFP4", "cuda", 150.0, &rec) != 0);
    assert(eval_gate(doc, "nonexistent", "FP8", "cuda", 100.0, &rec) != 0);
    assert(eval_gate(doc, "glm-5.4", "INT2", "cuda", 100.0, &rec) != 0);
    assert(eval_gate(doc, "glm-5.4", "NVFP4", "rocm", 100.0, &rec) != 0);
}

static void test_pack_audit_and_completion_json(void)
{
    char tmpl[] = "/tmp/sparkpipe_sota_test_XXXXXX";
    char *dir = mkdtemp(tmpl);
    assert(dir != NULL);
    char shard[256];
    char partial[256];
    char sidecar[280];
    char hex[SPARK_SHA256_HEX_BYTES];
    char sc_line[160];
    const char *payload = "sparkpipe-phase2-shard";
    snprintf(shard, sizeof(shard), "%s/ling33_flash.fp8.tp16.rank0.sp", dir);
    snprintf(partial, sizeof(partial), "%s/ling33_flash.fp8.tp16.rank1.sp.part.123", dir);
    snprintf(sidecar, sizeof(sidecar), "%s.sha256", shard);
    write_file_bytes(shard, payload, strlen(payload));
    assert(!spark_sota_verify_pack_dir("ling-3.3-flash", "FP8", dir, false).ready);
    assert(!spark_sota_verify_pack_dir("ling-3.3-flash", "FP8", dir, true).ready);
    write_file_bytes(partial, "incomplete", 10u);
    assert(!spark_sota_verify_pack_dir("ling-3.3-flash", "FP8", dir, true).ready);
    assert(SparkSha256File(shard, hex) == SPARK_STATUS_OK);
    snprintf(sc_line, sizeof(sc_line), "%s  ling33_flash.fp8.tp16.rank0.sp\n", hex);
    write_file_bytes(sidecar, sc_line, strlen(sc_line));
    assert(!spark_sota_verify_pack_dir("ling-3.3-flash", "FP8", dir, false).ready);
    assert(!spark_sota_verify_pack_dir("ling-3.3-flash", "FP8", dir, true).ready);
    unlink(partial);
    write_file_bytes(sidecar, "   \n", 4u);
    assert(!spark_sota_verify_pack_dir("ling-3.3-flash", "FP8", dir, false).ready);
    write_file_bytes(sidecar, "not-a-64-char-hex-digest  shard\n", 32u);
    assert(!spark_sota_verify_pack_dir("ling-3.3-flash", "FP8", dir, false).ready);
    write_file_bytes(sidecar, "0000000000000000000000000000000000000000000000000000000000000000  shard\n", 73u);
    assert(!spark_sota_verify_pack_dir("ling-3.3-flash", "FP8", dir, true).ready);
    write_file_bytes(sidecar, sc_line, strlen(sc_line));
    SparkSotaPackAudit res = spark_sota_verify_pack_dir("ling-3.3-flash", "FP8", dir, true);
    assert(res.ready && res.shards_found == 1u && res.sha256_verified == 1u);
    unlink(shard);
    unlink(sidecar);

    snprintf(shard, sizeof(shard), "%s/river_decider_v0.tp1.rank00.pack", dir);
    snprintf(sidecar, sizeof(sidecar), "%s.sha256", shard);
    write_file_bytes(shard, "SPNP_TEST_PACK", 14u);
    assert(SparkSha256File(shard, hex) == SPARK_STATUS_OK);
    snprintf(sc_line, sizeof(sc_line), "%s  river_decider_v0.tp1.rank00.pack\n", hex);
    write_file_bytes(sidecar, sc_line, strlen(sc_line));
    res = spark_sota_verify_pack_dir("river-decider-v0", "FP8", dir, true);
    assert(res.ready && res.shards_found == 1u && res.sha256_verified == 1u);
    unlink(shard);
    unlink(sidecar);
    rmdir(dir);

    const char *ok_empty = "{\"usage\":{\"completion_tokens\":16},\"choices\":[{\"message\":{\"content\":\"\"}}]}";
    const char *bad_usage = "{\"usage\":{},\"choices\":[{\"message\":{\"content\":\"ok\"}}]}";
    uint32_t toks = 0u;
    char content[64];
    assert(spark_sota_parse_completion_json(ok_empty, strlen(ok_empty), &toks, content, sizeof(content)) == 0);
    assert(toks == 16u && content[0] == '\0');
    assert(spark_sota_parse_completion_json(bad_usage, strlen(bad_usage), &toks, content, sizeof(content)) != 0);
}

static void test_river_decider_contract_and_makefile(void)
{
    SparkJsonDocument cdoc;
    SparkJsonDocumentReset(&cdoc);
    assert(SparkJsonLoadFile("model_contracts/river_decider_v0_authoritative.json", &cdoc) == SPARK_STATUS_OK);
    int32_t root = SparkJsonGetRootToken(&cdoc);
    int32_t bind = SparkJsonFindObjectMember(&cdoc, root, "driver_binding");
    int32_t sym = SparkJsonFindObjectMember(&cdoc, bind, "c11_symbol");
    int32_t tps = SparkJsonFindObjectMember(&cdoc, bind, "supported_tp_degrees");
    assert(SparkJsonStringEquals(&cdoc, sym, "SparkRiver27bDeviceStageModelAt"));
    assert(SparkJsonGetArrayCount(&cdoc, tps) == 4u);
    SparkJsonDocumentDestroy(&cdoc);
    check_cmd_contains(
        "make -n SHARED_LIBRARY_EXT=so build/libriver_decider_v0_fp8_tp1_serving_adapter.so",
        "-DRIVER_DECIDER_V0=1");
    check_cmd_contains(
        "make -n SHARED_LIBRARY_EXT=so build/libriver_decider_v0_bf16_tp2_serving_adapter.so",
        "-DRIVER_DECIDER_V0=1");
}

int main(void)
{
    SparkJsonDocument doc;
    SparkJsonDocumentReset(&doc);
    assert(SparkJsonLoadFile("model_contracts/frontier_sota_baselines.json", &doc) == SPARK_STATUS_OK);
    test_quant_matrix_and_aliases(&doc);
    test_sota_gate_and_fail_closed(&doc);
    test_pack_audit_and_completion_json();
    test_river_decider_contract_and_makefile();
    SparkJsonDocumentDestroy(&doc);
    printf("PASS test_phase2_quant_sota_harness (pure C11)\n");
    return 0;
}
