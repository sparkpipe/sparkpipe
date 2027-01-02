#include "tools/sparkpipe_dsv41_sota.h"
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

int main(void) {
    SparkDsv41Consts c;
    assert(spark_dsv41_load_consts("config/dsv41_tp4_replicas.json", &c) == 0);
    assert(c.vocab_size == 129280u);
    assert(c.hidden_size == 5120u);
    assert(c.kv_physical_pages == 36608u);
    assert(c.max_sequences == 64u);
    assert(c.max_inflight == 32u);

    SparkDsv41DeploymentSpec spec;
    memset(&spec, 0, sizeof(spec));
    snprintf(spec.lane_id, sizeof(spec.lane_id), "f1_s0_18631");
    spec.port = 18631u;
    spec.draft_port = 7711u;
    spec.output_vocabulary = 0u;
    spec.kv_physical_pages = c.kv_physical_pages;

    char buf[512];
    assert(spark_dsv41_render_deployment(&spec, buf, sizeof(buf)) > 0);
    assert(strstr(buf, "\"output_vocabulary\":129280") != NULL);
    assert(strstr(buf, "\"kv_physical_pages\":36608") != NULL);
    assert(strstr(buf, "\"draft_port\":7711") != NULL);

    spec.output_vocabulary = 131072u;
    assert(spark_dsv41_render_deployment(&spec, buf, sizeof(buf)) > 0);
    assert(strstr(buf, "\"output_vocabulary\":131072") != NULL);

    assert(spark_dsv41_render_rank_adapter_config(&spec, 3u, buf, sizeof(buf)) > 0);
    assert(strstr(buf, "\"rank_index\":3") != NULL);
    assert(strstr(buf, "\"taps\":{\"rank\":3}") != NULL);

    char d1[] = "/tmp/sp_swap_a_XXXXXX";
    char d2[] = "/tmp/sp_swap_b_XXXXXX";
    assert(mkdtemp(d1) != NULL && mkdtemp(d2) != NULL);
    char fa[256], fb[256];
    snprintf(fa, sizeof(fa), "%s/tag", d1);
    snprintf(fb, sizeof(fb), "%s/tag", d2);
    FILE *f = fopen(fa, "wb"); assert(f); fputs("OLD", f); fclose(f);
    f = fopen(fb, "wb"); assert(f); fputs("NEW", f); fclose(f);

    assert(spark_atomic_swap_dir(d1, d2) == 0);
    char rd[8] = {0};
    f = fopen(fa, "rb"); assert(f); assert(fread(rd, 1, 3, f) == 3); fclose(f);
    assert(strcmp(rd, "NEW") == 0);
    assert(access(d2, F_OK) != 0);

    unlink(fa); rmdir(d1);
    printf("PASS test_dsv41_tp4_rollout (pure C11, no staged leak)\n");
    return 0;
}
