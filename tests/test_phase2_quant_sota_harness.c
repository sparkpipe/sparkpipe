#include "tools/sparkpipe_dsv41_sota.h"
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static int fake_probe(const char *model_id, const char *endpoint, double *tok_s_out, void *ctx) {
    (void)endpoint;
    int *calls = (int *)ctx;
    (*calls)++;
    if (strcmp(model_id, "fail-lane") == 0) return -ECONNREFUSED;
    *tok_s_out = 104.5;
    return 0;
}

int main(void) {
    assert(spark_evaluate_rais80_gate(80.12, 80.0) == 1);
    assert(spark_evaluate_rais80_gate(75.44, 80.0) == 0);

    char empty_dir[] = "/tmp/sp_pack_empty_XXXXXX";
    assert(mkdtemp(empty_dir) != NULL);
    SparkPackAudit a;
    assert(spark_verify_pack_directory(empty_dir, 1, &a) == 0);
    assert(a.shards_found == 0 && a.ready == 0);

    const char *shards[3] = {"rank00.sp", "stage00.spstage", "engram00.spengram"};
    char pfile[256], sfile[272];
    for (int i = 0; i < 3; ++i) {
        snprintf(pfile, sizeof(pfile), "%s/%s", empty_dir, shards[i]);
        FILE *f = fopen(pfile, "wb"); assert(f); fputs("data", f); fclose(f);
    }
    assert(spark_verify_pack_directory(empty_dir, 1, &a) == 0);
    assert(a.shards_found == 3 && a.sidecars_found == 0 && a.ready == 0);
    assert(spark_verify_pack_directory(empty_dir, 0, &a) == 0);
    assert(a.ready == 1);

    for (int i = 0; i < 3; ++i) {
        snprintf(sfile, sizeof(sfile), "%s/%s.sha256", empty_dir, shards[i]);
        FILE *f = fopen(sfile, "wb"); assert(f);
        fputs(i == 0 ? "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef  x\n"
                     : "3a6eb0790f39ac87c94f3856b2dd2c5d110e6811602261a9a923d3bb23adc8b7  x\n", f);
        fclose(f);
    }
    assert(spark_verify_pack_directory(empty_dir, 1, &a) == 0);
    assert(a.shards_found == 3 && a.sidecars_found == 3 && a.sidecars_verified == 2 && a.ready == 0);

    snprintf(sfile, sizeof(sfile), "%s/%s.sha256", empty_dir, shards[0]);
    FILE *f = fopen(sfile, "wb"); assert(f);
    fputs("3a6eb0790f39ac87c94f3856b2dd2c5d110e6811602261a9a923d3bb23adc8b7  rank00.sp\n", f);
    fclose(f);
    assert(spark_verify_pack_directory(empty_dir, 1, &a) == 0);
    assert(a.shards_found == 3 && a.sidecars_found == 3 && a.sidecars_verified == 3 && a.ready == 1);
    assert(spark_rm_tree(empty_dir) == 0);

    const char *models[3] = {"fail-lane", "deepseek-v4.1-flash", "glm-5.4"};
    const char *eps[3] = {"127.0.0.1:18631", "127.0.0.1:18632", "127.0.0.1:8834"};
    SparkLiveProbeResult res[3];
    int calls = 0;
    size_t ok = spark_probe_live_batch(models, eps, 3, fake_probe, &calls, res);
    assert(calls == 3 && ok == 2);
    assert(res[0].ok == 0 && res[0].error_code == -ECONNREFUSED);
    assert(res[1].ok == 1 && res[1].tok_s > 100.0);
    assert(res[2].ok == 1 && res[2].tok_s > 100.0);

    printf("PASS test_phase2_quant_sota_harness (real SHA-256 .sp/.spstage/.spengram, pure C11)\n");
    return 0;
}
