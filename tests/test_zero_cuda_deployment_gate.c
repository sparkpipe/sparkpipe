#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include "tools/sparkpipe_zero_cuda_audit.h"

static void put_u16le(uint8_t *p, uint16_t v)
{
    p[0] = (uint8_t)(v & 0xffu);
    p[1] = (uint8_t)((v >> 8u) & 0xffu);
}

static void put_u32le(uint8_t *p, uint32_t v)
{
    p[0] = (uint8_t)(v & 0xffu);
    p[1] = (uint8_t)((v >> 8u) & 0xffu);
    p[2] = (uint8_t)((v >> 16u) & 0xffu);
    p[3] = (uint8_t)((v >> 24u) & 0xffu);
}

static void put_u64le(uint8_t *p, uint64_t v)
{
    put_u32le(p, (uint32_t)(v & 0xffffffffu));
    put_u32le(p + 4u, (uint32_t)((v >> 32u) & 0xffffffffu));
}

static bool write_minimal_elf64(const char *path, const char *soname)
{
    uint8_t buf[512];
    size_t slen = strlen(soname);
    size_t str_sz = (1u + slen + 1u + 7u) & ~7u;
    size_t str_off = 64u;
    size_t dyn_off = str_off + str_sz;
    size_t sh_off = dyn_off + 32u;
    size_t total = sh_off + 192u;
    FILE *fp = NULL;
    if (total > sizeof(buf)) {
        return false;
    }
    memset(buf, 0, total);
    memcpy(buf, "\x7f""ELF\x02\x01\x01", 7u);
    put_u16le(buf + 16u, 2u);
    put_u16le(buf + 18u, 62u);
    put_u32le(buf + 20u, 1u);
    put_u64le(buf + 40u, sh_off);
    put_u16le(buf + 52u, 64u);
    put_u16le(buf + 58u, 64u);
    put_u16le(buf + 60u, 3u);
    memcpy(buf + str_off + 1u, soname, slen);
    put_u64le(buf + dyn_off, 1u);
    put_u64le(buf + dyn_off + 8u, 1u);
    put_u32le(buf + sh_off + 64u + 4u, 3u);
    put_u64le(buf + sh_off + 64u + 24u, str_off);
    put_u64le(buf + sh_off + 64u + 32u, str_sz);
    put_u64le(buf + sh_off + 64u + 48u, 1u);
    put_u32le(buf + sh_off + 128u + 4u, 6u);
    put_u64le(buf + sh_off + 128u + 24u, dyn_off);
    put_u64le(buf + sh_off + 128u + 32u, 32u);
    put_u32le(buf + sh_off + 128u + 40u, 1u);
    put_u64le(buf + sh_off + 128u + 48u, 8u);
    put_u64le(buf + sh_off + 128u + 56u, 16u);
    fp = fopen(path, "wb");
    if (!fp) {
        return false;
    }
    bool ok = fwrite(buf, 1u, total, fp) == total;
    fclose(fp);
    return ok;
}

static bool list_contains(const SparkZcaList *list, const char *sub)
{
    for (uint32_t i = 0u; i < list->count; i++) {
        if (strstr(list->items[i], sub) != NULL) {
            return true;
        }
    }
    return false;
}

static void test_elf_and_maps(void)
{
    char dir[] = "/tmp/spark_zca_XXXXXX";
    char path[256];
    SparkZcaList hits;
    assert(mkdtemp(dir) != NULL);
    snprintf(path, sizeof(path), "%s/stale_bin", dir);
    assert(write_minimal_elf64(path, "libcudart.so.13"));
    memset(&hits, 0, sizeof(hits));
    spark_zca_inspect_binary(path, &hits);
    assert(list_contains(&hits, "libcudart.so.13"));
    unlink(path);

    snprintf(path, sizeof(path), "%s/note.txt", dir);
    FILE *fp = fopen(path, "wb");
    assert(fp != NULL);
    fputs("libcudart.so.13 mentioned in prose", fp);
    fclose(fp);
    memset(&hits, 0, sizeof(hits));
    spark_zca_inspect_binary(path, &hits);
    assert(hits.count == 0u);
    unlink(path);

    snprintf(path, sizeof(path), "%s/trunc.elf", dir);
    fp = fopen(path, "wb");
    assert(fp != NULL);
    fwrite("\x7f""ELF\x02\x01short", 1u, 11u, fp);
    fclose(fp);
    memset(&hits, 0, sizeof(hits));
    spark_zca_inspect_binary(path, &hits);
    assert(hits.count == 0u);
    unlink(path);
    rmdir(dir);

    const char *maps =
        "7f2a1000-7f2a2000 r-xp /usr/lib/libcuda.so.570.86\n"
        "7f2a4000-7f2a8000 r-xp /usr/local/cuda/lib64/libcublas.so.13\n"
        "7f2a9000-7f2ac000 r-xp /usr/lib/libnccl.so.2.23.4\n";
    memset(&hits, 0, sizeof(hits));
    spark_zca_find_libs(maps, strlen(maps), &hits);
    assert(hits.count == 3u);
    memset(&hits, 0, sizeof(hits));
    spark_zca_find_libs("libm.so.6 libpthread.so.0", 25u, &hits);
    assert(hits.count == 0u);
}

static void test_receipt_and_deployment(void)
{
    SparkZcaList issues;
    const char *tainted = "{\"models\":[{\"id\":\"dsv41\",\"runtime\":\"CUDA 13.0\",\"rais\":51.2}]}";
    memset(&issues, 0, sizeof(issues));
    spark_zca_audit_receipt(tainted, strlen(tainted), "rais_receipt", &issues);
    assert(list_contains(&issues, "CUDA 13.0"));

    const char *top_cuda = "{\"runtime\":\"cuBLAS 13\",\"libs\":\"libcudart.so.13\",\"spec\":false}";
    memset(&issues, 0, sizeof(issues));
    spark_zca_audit_receipt(top_cuda, strlen(top_cuda), "top_rec", &issues);
    assert(list_contains(&issues, "cites forbidden CUDA runtime"));
    assert(list_contains(&issues, "libcudart.so.13"));
    assert(list_contains(&issues, "spec=False"));

    const char *clean_rec = "{\"models\":[{\"id\":\"dsv41\",\"runtime\":\"SKL2-Direct-NVRM\",\"rais\":81.4}]}";
    memset(&issues, 0, sizeof(issues));
    spark_zca_audit_receipt(clean_rec, strlen(clean_rec), "clean_rec", &issues);
    assert(issues.count == 0u);

    const char *bad_dep =
        "{\"model\":\"kimi-k3.1-pro\",\"runtime\":\"CUDA 13.0\",\"libs\":\"libnccl.so.2\","
        "\"pack_path\":\"/mnt/cold-raid5/packs/k31.pack\",\"spec\":true,"
        "\"draft_server\":\"omen5090:7752\",\"speculation\":{\"enabled\":false,\"tap\":\"omen5090\"},"
        "\"speculator_mask\":0,\"runtime_limits\":{\"max_input_row_count\":64}}";
    memset(&issues, 0, sizeof(issues));
    spark_zca_audit_deploy(bad_dep, strlen(bad_dep), "dep_omen", &issues);
    assert(list_contains(&issues, "omen5090"));
    assert(list_contains(&issues, "CUDA 13.0"));
    assert(list_contains(&issues, "libnccl.so.2"));
    assert(list_contains(&issues, "/mnt/cold-raid5"));
    assert(list_contains(&issues, "speculator_mask=0"));
    assert(list_contains(&issues, "speculation.enabled=False"));

    const char *crippled =
        "{\"model\":\"glm-5.3\",\"spec\":false,"
        "\"runtime_limits\":{\"max_input_row_count\":1,\"max_shared_input_row_count\":1},"
        "\"adapter\":\"1-row-bringup\"}";
    memset(&issues, 0, sizeof(issues));
    spark_zca_audit_deploy(crippled, strlen(crippled), "dep_crippled", &issues);
    assert(list_contains(&issues, "spec=False"));
    assert(list_contains(&issues, "missing draft_server"));
    assert(list_contains(&issues, "1-row bring-up"));
    assert(list_contains(&issues, "bring-up adapter"));

    const char *clean_dep =
        "{\"model\":\"dsv41\",\"runtime\":\"SKL2-Direct-NVRM\",\"pack_path\":\"/sparkdata/packs/dsv41.pack\","
        "\"spec\":true,\"speculator_mask\":3,"
        "\"speculation\":{\"enabled\":true,\"draft_server\":\"172.30.3.235:7752\"},"
        "\"runtime_limits\":{\"max_input_row_count\":128,\"max_shared_input_row_count\":128}}";
    memset(&issues, 0, sizeof(issues));
    spark_zca_audit_deploy(clean_dep, strlen(clean_dep), "clean_dep", &issues);
    assert(issues.count == 0u);
}

static void test_raid_symlinks_and_protected(void)
{
    assert(!spark_zca_forbidden_raid(""));
    assert(!spark_zca_forbidden_raid("/sparkdata/packs/dsv41"));
    assert(!spark_zca_forbidden_raid("/mnt/cold-raid5-other/ok"));
    assert(spark_zca_forbidden_raid("/mnt/cold-raid5"));
    assert(spark_zca_forbidden_raid("/mnt/cold-raid5/models/x"));
    assert(spark_zca_forbidden_raid("/mnt/safe/../cold-raid5/x"));

    char dir[] = "/tmp/spark_zca_sym_XXXXXX";
    char bad_link[256];
    char good_link[256];
    SparkZcaList hits;
    assert(mkdtemp(dir) != NULL);
    snprintf(bad_link, sizeof(bad_link), "%s/bad_link", dir);
    snprintf(good_link, sizeof(good_link), "%s/good_link", dir);
    assert(symlink("/mnt/cold-raid5/models/dsv41", bad_link) == 0);
    assert(symlink(dir, good_link) == 0);
    memset(&hits, 0, sizeof(hits));
    spark_zca_audit_symlinks(dir, 2u, &hits);
    assert(hits.count == 1u);
    unlink(bad_link);
    unlink(good_link);
    rmdir(dir);

    assert(!spark_zca_protected_target("quad5090-1"));
    assert(!spark_zca_protected_target("fleet0"));
    assert(!spark_zca_protected_target("m5u2"));
    assert(spark_zca_protected_target("m5u0"));
    assert(spark_zca_protected_target("m5u1"));
    assert(spark_zca_protected_target("fleet5"));
    assert(spark_zca_protected_target("fleet5-rank0"));
}

static void test_rais_file_gate(void)
{
    SparkJsonDocument doc;
    SparkZcaList rows;
    memset(&doc, 0, sizeof(doc));
    memset(&rows, 0, sizeof(rows));
    if (SparkJsonLoadFile("site/rais-data.json", &doc) != SPARK_STATUS_OK) {
        SparkJsonDocumentDestroy(&doc);
        return;
    }
    int32_t root = SparkJsonGetRootToken(&doc);
    assert(root >= 0);
    spark_zca_rais_rows(&doc, root, "rais-data", &rows);
    const char *strict = getenv("SPARKPIPE_STRICT_RAIS_ZERO_CUDA");
    if (strict && strcmp(strict, "1") == 0) {
        assert(rows.count == 0u);
    } else {
        assert(rows.count <= SPARK_ZCA_LEGACY_RAIS_CUDA_CEILING);
    }
    SparkJsonDocumentDestroy(&doc);
}

int main(void)
{
    test_elf_and_maps();
    test_receipt_and_deployment();
    test_raid_symlinks_and_protected();
    test_rais_file_gate();
    printf("PASS test_zero_cuda_deployment_gate (C11)\n");
    return 0;
}
