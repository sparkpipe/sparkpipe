#ifndef SPARKPIPE_DSV41_SOTA_H
#define SPARKPIPE_DSV41_SOTA_H

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <ctype.h>
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>
#ifdef __linux__
#include <sys/syscall.h>
#ifndef RENAME_EXCHANGE
#define RENAME_EXCHANGE 2
#endif
#endif

typedef struct {
    uint32_t vocab_size, hidden_size, max_sequences, max_inflight;
    uint32_t kv_pages_per_seq, kv_physical_pages, kv_logical_pages;
    uint64_t kv_backing_bytes;
} SparkDsv41Consts;

typedef struct {
    char lane_id[32];
    uint32_t port, draft_port, output_vocabulary, kv_physical_pages;
} SparkDsv41DeploymentSpec;

typedef struct {
    size_t shards_found, sidecars_found, sidecars_verified;
    uint64_t total_bytes;
    int ready;
} SparkPackAudit;

typedef struct {
    const char *model_id, *endpoint;
    int ok, error_code;
    double tok_s;
} SparkLiveProbeResult;

typedef int (*SparkLiveProbeFn)(const char *model_id, const char *endpoint, double *tok_s_out, void *ctx);

static inline uint32_t spark_rotr32(uint32_t x, uint32_t n) { return (x >> n) | (x << (32u - n)); }

static inline void spark_sha256_block(uint32_t h[8], const uint8_t blk[64]) {
    static const uint32_t k[64] = {
        0x428a2f98u,0x71374491u,0xb5c0fbcfu,0xe9b5dba5u,0x3956c25bu,0x59f111f1u,0x923f82a4u,0xab1c5ed5u,
        0xd807aa98u,0x12835b01u,0x243185beu,0x550c7dc3u,0x72be5d74u,0x80deb1feu,0x9bdc06a7u,0xc19bf174u,
        0xe49b69c1u,0xefbe4786u,0x0fc19dc6u,0x240ca1ccu,0x2de92c6fu,0x4a7484aau,0x5cb0a9dcu,0x76f988dau,
        0x983e5152u,0xa831c66du,0xb00327c8u,0xbf597fc7u,0xc6e00bf3u,0xd5a79147u,0x06ca6351u,0x14292967u,
        0x27b70a85u,0x2e1b2138u,0x4d2c6dfcu,0x53380d13u,0x650a7354u,0x766a0abbu,0x81c2c92eu,0x92722c85u,
        0xa2bfe8a1u,0xa81a664bu,0xc24b8b70u,0xc76c51a3u,0xd192e819u,0xd6990624u,0xf40e3585u,0x106aa070u,
        0x19a4c116u,0x1e376c08u,0x2748774cu,0x34b0bcb5u,0x391c0cb3u,0x4ed8aa4au,0x5b9cca4fu,0x682e6ff3u,
        0x748f82eeu,0x78a5636fu,0x84c87814u,0x8cc70208u,0x90befffau,0xa4506cebu,0xbef9a3f7u,0xc67178f2u
    };
    uint32_t w[64];
    for (int i = 0; i < 16; ++i)
        w[i] = ((uint32_t)blk[i * 4] << 24) | ((uint32_t)blk[i * 4 + 1] << 16) |
               ((uint32_t)blk[i * 4 + 2] << 8) | (uint32_t)blk[i * 4 + 3];
    for (int i = 16; i < 64; ++i) {
        uint32_t s0 = spark_rotr32(w[i - 15], 7) ^ spark_rotr32(w[i - 15], 18) ^ (w[i - 15] >> 3);
        uint32_t s1 = spark_rotr32(w[i - 2], 17) ^ spark_rotr32(w[i - 2], 19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
    for (int i = 0; i < 64; ++i) {
        uint32_t S1 = spark_rotr32(e, 6) ^ spark_rotr32(e, 11) ^ spark_rotr32(e, 25);
        uint32_t ch = (e & f) ^ ((~e) & g);
        uint32_t t1 = hh + S1 + ch + k[i] + w[i];
        uint32_t S0 = spark_rotr32(a, 2) ^ spark_rotr32(a, 13) ^ spark_rotr32(a, 22);
        uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        uint32_t t2 = S0 + maj;
        hh = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
    }
    h[0] += a; h[1] += b; h[2] += c; h[3] += d; h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
}

static inline int spark_sha256_file_hex(const char *path, char hex_out[65]) {
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    uint32_t h[8] = {
        0x6a09e667u,0xbb67ae85u,0x3c6ef372u,0xa54ff53au,
        0x510e527fu,0x9b05688cu,0x1f83d9abu,0x5be0cd19u
    };
    uint8_t blk[64], io[4096];
    size_t blen = 0, rd;
    uint64_t total_bits = 0;
    while ((rd = fread(io, 1, sizeof(io), f)) > 0) {
        total_bits += (uint64_t)rd * 8u;
        size_t off = 0;
        while (off < rd) {
            size_t take = 64u - blen;
            if (take > rd - off) take = rd - off;
            memcpy(blk + blen, io + off, take);
            blen += take;
            off += take;
            if (blen == 64u) { spark_sha256_block(h, blk); blen = 0; }
        }
    }
    int err = ferror(f);
    fclose(f);
    if (err) return -1;
    blk[blen++] = 0x80u;
    if (blen > 56u) {
        memset(blk + blen, 0, 64u - blen);
        spark_sha256_block(h, blk);
        blen = 0;
    }
    memset(blk + blen, 0, 56u - blen);
    for (int i = 0; i < 8; ++i) blk[56 + i] = (uint8_t)(total_bits >> (56 - i * 8));
    spark_sha256_block(h, blk);
    for (int i = 0; i < 8; ++i) snprintf(hex_out + i * 8, 9, "%08x", h[i]);
    hex_out[64] = '\0';
    return 0;
}

static inline const char *spark_ds_find_key(const char *s, const char *key) {
    char pat[64];
    int n = snprintf(pat, sizeof(pat), "\"%s\"", key);
    if (n <= 0 || (size_t)n >= sizeof(pat)) return NULL;
    const char *p = strstr(s, pat);
    if (!p) return NULL;
    p += n;
    while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n' || *p == ':') ++p;
    return p;
}

static inline int spark_ds_parse_u64(const char *s, const char *key, uint64_t *out) {
    const char *p = spark_ds_find_key(s, key);
    if (!p || !isdigit((unsigned char)*p)) return -1;
    *out = strtoull(p, NULL, 10);
    return 0;
}

static inline int spark_dsv41_load_consts(const char *json_path, SparkDsv41Consts *out) {
    if (!json_path || !out) return -1;
    FILE *f = fopen(json_path, "rb");
    if (!f) return -1;
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return -1; }
    long sz = ftell(f);
    if (sz <= 0 || sz > 4 * 1024 * 1024) { fclose(f); return -1; }
    if (fseek(f, 0, SEEK_SET) != 0) { fclose(f); return -1; }
    char *buf = (char *)malloc((size_t)sz + 1u);
    if (!buf) { fclose(f); return -1; }
    size_t n = fread(buf, 1, (size_t)sz, f);
    fclose(f);
    buf[n] = '\0';
    uint64_t v = 0, h = 0, ms = 0, mi = 0, kps = 0, kpp = 0, klp = 0, kb = 0;
    int bad = spark_ds_parse_u64(buf, "DSV41_VOCAB_SIZE", &v) ||
              spark_ds_parse_u64(buf, "DSV41_HIDDEN_SIZE", &h) ||
              spark_ds_parse_u64(buf, "DSV41_RAIS80_MAX_SEQUENCES", &ms) ||
              spark_ds_parse_u64(buf, "DSV41_RAIS80_MAX_INFLIGHT", &mi) ||
              spark_ds_parse_u64(buf, "DSV41_RAIS80_KV_PAGES_PER_SEQ", &kps) ||
              spark_ds_parse_u64(buf, "DSV41_RAIS80_KV_PHYSICAL_PAGES", &kpp) ||
              spark_ds_parse_u64(buf, "DSV41_RAIS80_KV_LOGICAL_PAGES", &klp) ||
              spark_ds_parse_u64(buf, "DSV41_RAIS80_KV_BACKING_BYTES", &kb);
    free(buf);
    if (bad) return -1;
    out->vocab_size = (uint32_t)v;
    out->hidden_size = (uint32_t)h;
    out->max_sequences = (uint32_t)ms;
    out->max_inflight = (uint32_t)mi;
    out->kv_pages_per_seq = (uint32_t)kps;
    out->kv_physical_pages = (uint32_t)kpp;
    out->kv_logical_pages = (uint32_t)klp;
    out->kv_backing_bytes = kb;
    return 0;
}

static inline int spark_dsv41_render_deployment(
    const SparkDsv41DeploymentSpec *spec, char *buf, size_t cap) {
    if (!spec || !buf || cap == 0 || !spec->lane_id[0]) return -1;
    uint32_t out_vocab = spec->output_vocabulary ? spec->output_vocabulary : 129280u;
    int n = snprintf(buf, cap,
        "{\"lane_id\":\"%s\",\"port\":%u,\"draft_port\":%u,"
        "\"output_vocabulary\":%u,\"kv_physical_pages\":%u}",
        spec->lane_id, spec->port, spec->draft_port, out_vocab, spec->kv_physical_pages);
    return (n > 0 && (size_t)n < cap) ? n : -1;
}

static inline int spark_dsv41_render_rank_adapter_config(
    const SparkDsv41DeploymentSpec *spec, uint32_t rank_index, char *buf, size_t cap) {
    if (!spec || !buf || cap == 0) return -1;
    int n = snprintf(buf, cap,
        "{\"lane_id\":\"%s\",\"rank_index\":%u,\"taps\":{\"rank\":%u},"
        "\"kv_physical_pages\":%u}",
        spec->lane_id, rank_index, rank_index, spec->kv_physical_pages);
    return (n > 0 && (size_t)n < cap) ? n : -1;
}

static inline int spark_rm_tree(const char *path) {
    struct stat st;
    if (lstat(path, &st) != 0) return (errno == ENOENT) ? 0 : -1;
    if (!S_ISDIR(st.st_mode)) return unlink(path);
    DIR *d = opendir(path);
    if (!d) return -1;
    struct dirent *ent;
    char child[1024];
    int rc = 0;
    while ((ent = readdir(d)) != NULL) {
        if (strcmp(ent->d_name, ".") == 0 || strcmp(ent->d_name, "..") == 0) continue;
        int n = snprintf(child, sizeof(child), "%s/%s", path, ent->d_name);
        if (n <= 0 || (size_t)n >= sizeof(child) || spark_rm_tree(child) != 0) rc = -1;
    }
    closedir(d);
    return (rc == 0) ? rmdir(path) : -1;
}

static inline int spark_atomic_swap_dir(const char *target, const char *staged) {
    if (!target || !staged || !target[0] || !staged[0]) return -1;
#ifdef __linux__
#ifdef SYS_renameat2
    long rc = syscall(SYS_renameat2, AT_FDCWD, staged, AT_FDCWD, target, (unsigned int)RENAME_EXCHANGE);
    if (rc == 0) {
        (void)spark_rm_tree(staged);
        return 0;
    }
    if (errno != ENOSYS && errno != EINVAL) return -1;
#endif
#endif
    char backup[512];
    int bn = snprintf(backup, sizeof(backup), "%s.swapbak.%ld", target, (long)getpid());
    if (bn <= 0 || (size_t)bn >= sizeof(backup)) return -1;
    if (rename(target, backup) != 0) return -1;
    if (rename(staged, target) != 0) {
        (void)rename(backup, target);
        return -1;
    }
    (void)spark_rm_tree(backup);
    return 0;
}

static inline int spark_has_suffix(const char *s, const char *sfx) {
    size_t sl = strlen(s), xl = strlen(sfx);
    return sl >= xl && strcmp(s + sl - xl, sfx) == 0;
}

static inline int spark_is_pack_shard(const char *name) {
    return spark_has_suffix(name, ".sp") || spark_has_suffix(name, ".pack") ||
           spark_has_suffix(name, ".spstage") || spark_has_suffix(name, ".spengram");
}

static inline int spark_verify_pack_directory(
    const char *dir_path, int verify_sha256, SparkPackAudit *out) {
    if (!dir_path || !out) return -1;
    memset(out, 0, sizeof(*out));
    DIR *d = opendir(dir_path);
    if (!d) return -1;
    struct dirent *ent;
    char full[1024];
    while ((ent = readdir(d)) != NULL) {
        const char *name = ent->d_name;
        if (!spark_is_pack_shard(name)) continue;
        int n = snprintf(full, sizeof(full), "%s/%s", dir_path, name);
        if (n <= 0 || (size_t)n >= sizeof(full)) continue;
        struct stat st;
        if (stat(full, &st) != 0 || !S_ISREG(st.st_mode)) continue;
        out->shards_found++;
        out->total_bytes += (uint64_t)st.st_size;
        char sf[1040];
        if (snprintf(sf, sizeof(sf), "%s.sha256", full) < (int)sizeof(sf)) {
            FILE *f = fopen(sf, "rb");
            if (f) {
                char expected[80];
                size_t rd = fread(expected, 1, 64, f);
                fclose(f);
                out->sidecars_found++;
                int ok_hex = (rd == 64);
                for (size_t i = 0; ok_hex && i < 64; ++i) {
                    if (!isxdigit((unsigned char)expected[i])) ok_hex = 0;
                    else expected[i] = (char)tolower((unsigned char)expected[i]);
                }
                expected[64] = '\0';
                if (ok_hex && verify_sha256) {
                    char actual[65];
                    if (spark_sha256_file_hex(full, actual) == 0 && memcmp(actual, expected, 64) == 0)
                        out->sidecars_verified++;
                }
            }
        }
    }
    closedir(d);
    out->ready = (out->shards_found > 0) &&
                 (!verify_sha256 ||
                  (out->sidecars_found == out->shards_found &&
                   out->sidecars_verified == out->shards_found));
    return 0;
}

static inline int spark_evaluate_rais80_gate(double measured_rais, double floor_rais) {
    return (measured_rais >= floor_rais) ? 1 : 0;
}

static inline size_t spark_probe_live_batch(
    const char *const *models, const char *const *endpoints, size_t count,
    SparkLiveProbeFn probe_fn, void *ctx, SparkLiveProbeResult *results) {
    if (!models || !endpoints || !probe_fn || !results) return 0;
    size_t passed = 0;
    for (size_t i = 0; i < count; ++i) {
        results[i].model_id = models[i];
        results[i].endpoint = endpoints[i];
        results[i].tok_s = 0.0;
        int rc = probe_fn(models[i], endpoints[i], &results[i].tok_s, ctx);
        results[i].error_code = rc;
        results[i].ok = (rc == 0) ? 1 : 0;
        if (rc == 0) passed++;
    }
    return passed;
}

#endif
