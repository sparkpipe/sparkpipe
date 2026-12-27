#ifndef SPARKPIPE_SPARK_SKL2_BUNDLE_H
#define SPARKPIPE_SPARK_SKL2_BUNDLE_H

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "sparkpipe/spark_sha256.h"
#include "sparkpipe/spark_status.h"

#ifdef __cplusplus
extern "C" {
#endif

enum
{
    SPARK_SKL2_BUNDLE_MAGIC_LEN = 8u,
    SPARK_SKL2_BUNDLE_VERSION = 2u,
    SPARK_SKL2_BUNDLE_ARCH_LEN = 16u,
    SPARK_SKL2_BUNDLE_NAME_LEN = 64u,
    SPARK_SKL2_BUNDLE_VER_LEN = 16u,
    SPARK_SKL2_BUNDLE_MAX_KERNELS = 65536u
};

typedef struct SparkSkl2BundleHeader
{
    uint8_t magic[SPARK_SKL2_BUNDLE_MAGIC_LEN];
    uint32_t version;
    uint32_t header_bytes;
    char arch[SPARK_SKL2_BUNDLE_ARCH_LEN];
    char primitive_name[SPARK_SKL2_BUNDLE_NAME_LEN];
    char primitive_version[SPARK_SKL2_BUNDLE_VER_LEN];
    uint8_t sha256[SPARK_SHA256_DIGEST_BYTES];
    uint32_t kernel_count;
    uint32_t kernel_table_bytes;
    uint64_t manifest_bytes;
    uint64_t cubin_bytes;
} SparkSkl2BundleHeader;

typedef struct SparkSkl2Bundle
{
    uint8_t *raw;
    size_t raw_bytes;
    int32_t owns_raw;
    SparkSkl2BundleHeader header;
    const char **kernel_names;
    const char *manifest;
    uint64_t manifest_bytes;
    const uint8_t *cubin;
    uint64_t cubin_bytes;
} SparkSkl2Bundle;

static inline uint32_t SparkSkl2ReadLe32(const uint8_t *p)
{
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8u) | ((uint32_t)p[2] << 16u) | ((uint32_t)p[3] << 24u);
}

static inline uint64_t SparkSkl2ReadLe64(const uint8_t *p)
{
    uint64_t v = 0u;
    for (uint32_t i = 0u; i < (uint32_t)sizeof(uint64_t); ++i)
        v |= ((uint64_t)p[i]) << (i * 8u);
    return v;
}

static inline void SparkSkl2BundleClose(SparkSkl2Bundle *bundle)
{
    if (bundle == NULL) return;
    free((void *)bundle->kernel_names);
    if (bundle->owns_raw) free(bundle->raw);
    memset(bundle, 0, sizeof(*bundle));
}

static inline SparkStatus SparkSkl2BundleVerify(const SparkSkl2Bundle *bundle)
{
    static const uint8_t kMagic[SPARK_SKL2_BUNDLE_MAGIC_LEN] = { 'S', 'K', 'L', '2', 'B', 'I', 'N', '\0' };
    static const uint8_t kZeros[SPARK_SHA256_DIGEST_BYTES] = { 0 };
    if (bundle == NULL || bundle->raw == NULL) return SPARK_STATUS_INVALID_ARGUMENT;
    if (bundle->raw_bytes < sizeof(SparkSkl2BundleHeader)) return SPARK_STATUS_PARSE_ERROR;
    if (memcmp(bundle->header.magic, kMagic, sizeof(kMagic)) != 0) return SPARK_STATUS_PARSE_ERROR;
    if (bundle->header.version != SPARK_SKL2_BUNDLE_VERSION) return SPARK_STATUS_UNSUPPORTED;
    if (bundle->header.header_bytes != (uint32_t)sizeof(SparkSkl2BundleHeader)) return SPARK_STATUS_PARSE_ERROR;
    if (memchr(bundle->header.arch, '\0', sizeof(bundle->header.arch)) == NULL ||
        memchr(bundle->header.primitive_name, '\0', sizeof(bundle->header.primitive_name)) == NULL ||
        memchr(bundle->header.primitive_version, '\0', sizeof(bundle->header.primitive_version)) == NULL)
        return SPARK_STATUS_PARSE_ERROR;
    if (bundle->header.kernel_count == 0u || bundle->header.kernel_count > SPARK_SKL2_BUNDLE_MAX_KERNELS)
        return SPARK_STATUS_PARSE_ERROR;
    uint64_t payload_offset = (uint64_t)bundle->header.header_bytes;
    if (payload_offset > (uint64_t)bundle->raw_bytes) return SPARK_STATUS_PARSE_ERROR;
    uint64_t rem = (uint64_t)bundle->raw_bytes - payload_offset;
    uint64_t kt = (uint64_t)bundle->header.kernel_table_bytes;
    uint64_t mb = bundle->header.manifest_bytes, cb = bundle->header.cubin_bytes;
    if (kt > rem || mb > rem - kt || cb != rem - kt - mb || mb < 2u || cb == 0u ||
        mb > (uint64_t)SIZE_MAX || cb > (uint64_t)SIZE_MAX) return SPARK_STATUS_PARSE_ERROR;
    const uint8_t *mp = bundle->raw + payload_offset + kt;
    if (memchr(mp, '\0', (size_t)mb) != mp + mb - 1u) return SPARK_STATUS_PARSE_ERROR;
    size_t sha_off = offsetof(SparkSkl2BundleHeader, sha256), sha_end = sha_off + sizeof(kZeros);
    SparkSha256Context sha;
        uint8_t digest[SPARK_SHA256_DIGEST_BYTES];
    SparkSha256Initialize(&sha);
    SparkSha256Update(&sha, bundle->raw, sha_off);
    SparkSha256Update(&sha, kZeros, sizeof(kZeros));
    SparkSha256Update(&sha, bundle->raw + sha_end, bundle->raw_bytes - sha_end);
    SparkSha256Finalize(&sha, digest);
    if (memcmp(digest, bundle->header.sha256, sizeof(digest)) != 0) return SPARK_STATUS_TARGET_MISMATCH;
    return SPARK_STATUS_OK;
}

static inline SparkStatus SparkSkl2BundleOpenMemory(const uint8_t *data, size_t data_bytes, SparkSkl2Bundle *out)
{
    if (data == NULL || out == NULL) return SPARK_STATUS_INVALID_ARGUMENT;
    memset(out, 0, sizeof(*out));
    if (data_bytes < sizeof(SparkSkl2BundleHeader)) return SPARK_STATUS_PARSE_ERROR;
    out->raw = (uint8_t *)(uintptr_t)data;
        out->raw_bytes = data_bytes;
        out->owns_raw = 0;
    size_t off = 0u;
    memcpy(out->header.magic, data + off, sizeof(out->header.magic));
        off += sizeof(out->header.magic);
    out->header.version = SparkSkl2ReadLe32(data + off);
        off += sizeof(uint32_t);
    out->header.header_bytes = SparkSkl2ReadLe32(data + off);
        off += sizeof(uint32_t);
    memcpy(out->header.arch, data + off, sizeof(out->header.arch));
        off += sizeof(out->header.arch);
    memcpy(out->header.primitive_name, data + off, sizeof(out->header.primitive_name));
        off += sizeof(out->header.primitive_name);
    memcpy(out->header.primitive_version, data + off, sizeof(out->header.primitive_version));
        off += sizeof(out->header.primitive_version);
    memcpy(out->header.sha256, data + off, sizeof(out->header.sha256));
        off += sizeof(out->header.sha256);
    out->header.kernel_count = SparkSkl2ReadLe32(data + off);
        off += sizeof(uint32_t);
    out->header.kernel_table_bytes = SparkSkl2ReadLe32(data + off);
        off += sizeof(uint32_t);
    out->header.manifest_bytes = SparkSkl2ReadLe64(data + off);
        off += sizeof(uint64_t);
    out->header.cubin_bytes = SparkSkl2ReadLe64(data + off);
    SparkStatus st = SparkSkl2BundleVerify(out);
    if (st != SPARK_STATUS_OK) {
        SparkSkl2BundleClose(out);
        return st;
    }
    const char *kt = (const char *)(data + out->header.header_bytes);
    size_t kt_len = (size_t)out->header.kernel_table_bytes, cursor = 0u;
    out->kernel_names = (const char **)calloc(out->header.kernel_count, sizeof(const char *));
    if (out->kernel_names == NULL) {
        SparkSkl2BundleClose(out);
        return SPARK_STATUS_CAPACITY_EXCEEDED;
    }
    for (uint32_t i = 0u; i < out->header.kernel_count; ++i)
    {
        if (cursor >= kt_len) {
            SparkSkl2BundleClose(out);
            return SPARK_STATUS_PARSE_ERROR;
        }
        const void *nul = memchr(kt + cursor, '\0', kt_len - cursor);
        if (nul == NULL || (const char *)nul == kt + cursor) {
            SparkSkl2BundleClose(out);
            return SPARK_STATUS_PARSE_ERROR;
        }
        out->kernel_names[i] = kt + cursor;
        cursor = (size_t)((const char *)nul - kt) + 1u;
    }
    if (cursor != kt_len) {
        SparkSkl2BundleClose(out);
        return SPARK_STATUS_PARSE_ERROR;
    }
    out->manifest = (const char *)(data + out->header.header_bytes + kt_len);
    out->manifest_bytes = out->header.manifest_bytes - 1u;
    out->cubin = data + out->header.header_bytes + kt_len + (size_t)out->header.manifest_bytes;
    out->cubin_bytes = out->header.cubin_bytes;
    return SPARK_STATUS_OK;
}

static inline SparkStatus SparkSkl2BundleOpen(const char *path, SparkSkl2Bundle *out)
{
    if (path == NULL || out == NULL) return SPARK_STATUS_INVALID_ARGUMENT;
    memset(out, 0, sizeof(*out));
    FILE *f = fopen(path, "rb");
    if (f == NULL) return SPARK_STATUS_NOT_FOUND;
    if (fseek(f, 0, SEEK_END) != 0) {
        fclose(f);
        return SPARK_STATUS_IO_ERROR;
    }
    int64_t sz_l = (int64_t)ftell(f);
    if (sz_l <= 0 || (uint64_t)sz_l > (uint64_t)SIZE_MAX) {
        fclose(f);
        return SPARK_STATUS_PARSE_ERROR;
    }
    if (fseek(f, 0, SEEK_SET) != 0) {
        fclose(f);
        return SPARK_STATUS_IO_ERROR;
    }
    size_t n = (size_t)sz_l;
    uint8_t *buf = (uint8_t *)malloc(n);
    if (buf == NULL) {
        fclose(f);
        return SPARK_STATUS_CAPACITY_EXCEEDED;
    }
    if (fread(buf, 1u, n, f) != n) {
        free(buf);
        fclose(f);
        return SPARK_STATUS_IO_ERROR;
    }
    fclose(f);
    SparkStatus st = SparkSkl2BundleOpenMemory(buf, n, out);
    if (st != SPARK_STATUS_OK)
    {
        free(buf);
        return st;
    }
    out->owns_raw = 1;
    return SPARK_STATUS_OK;
}

static inline SparkStatus SparkSkl2BundleVerifySymbols(const SparkSkl2Bundle *bundle, const char *expected_arch,
    const char *const *required_names, uint32_t required_count)
{
    SparkStatus st = SparkSkl2BundleVerify(bundle);
    if (st != SPARK_STATUS_OK) return st;
    if (expected_arch != NULL && expected_arch[0] != '\0' && strcmp(bundle->header.arch, expected_arch) != 0)
        return SPARK_STATUS_TARGET_MISMATCH;
    if (required_count > 0u && required_names == NULL) return SPARK_STATUS_INVALID_ARGUMENT;
    for (uint32_t i = 0u; i < required_count; ++i)
    {
        if (required_names[i] == NULL) return SPARK_STATUS_INVALID_ARGUMENT;
        int32_t found = 0;
        for (uint32_t j = 0u; j < bundle->header.kernel_count; ++j)
        {
            if (strcmp(bundle->kernel_names[j], required_names[i]) == 0)
            {
                found = 1;
                break;
            }
        }
        if (!found) return SPARK_STATUS_NOT_FOUND;
    }
    return SPARK_STATUS_OK;
}

#ifdef __cplusplus
}
#endif

#endif
