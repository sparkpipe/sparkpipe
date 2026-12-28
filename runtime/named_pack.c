#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif
#include "sparkpipe/spark_named_pack.h"
#include "sparkpipe/spark_error_site.h"
#include "sparkpipe/spark_json.h"

#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

struct SparkNamedPackPrivate {
    SparkJsonDocument document;
};

static struct SparkNamedPackPrivate *pack_open_private(void)
{
    return (struct SparkNamedPackPrivate *)calloc(1u, sizeof(struct SparkNamedPackPrivate));
}

static void pack_close_private(struct SparkNamedPackPrivate *priv)
{
    free(priv);
}

static char *pack_open_manifest_buf(size_t bytes)
{
    return (char *)malloc(bytes);
}

static void pack_free_manifest_buf(char *buf)
{
    free(buf);
}

static uint64_t PackLoadQword(const uint8_t *p)
{
    uint64_t value = 0u;
    for (uint32_t index = 0u; index < 8u; index++) {
        value |= (uint64_t)p[index] << (8u * index);
    }
    return value;
}

static uint32_t PackLoadDword(const uint8_t *p)
{
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8u) |
        ((uint32_t)p[2] << 16u) | ((uint32_t)p[3] << 24u);
}

static SparkStatus PackPread(int32_t fd, void *dst, size_t bytes, off_t offset)
{
    if (offset < 0 || (uint64_t)bytes > (uint64_t)INT64_MAX - (uint64_t)offset) {
        return SPARK_STATUS_IO_ERROR;
    }
    uint8_t *out = (uint8_t *)dst;
    for (size_t done = 0u; done < bytes;) {
        const size_t rem = bytes - done;
        const size_t chunk = rem > (size_t)INT32_MAX ? (size_t)INT32_MAX : rem;
        const ssize_t got = pread(fd, out + done, chunk, offset + (off_t)done);
        if (got < 0 && errno == EINTR) {
            continue;
        }
        if (got <= 0) {
            return SPARK_STATUS_IO_ERROR;
        }
        done += (size_t)got;
    }
    return SPARK_STATUS_OK;
}

static int32_t PackHeaderValid(
    const SparkNamedPack *pack,
    uint32_t magic,
    uint32_t version,
    uint64_t manifest_bytes)
{
    if (pack->magic != magic || pack->version != version || !manifest_bytes) {
        return 0;
    }
    if (pack->file_bytes < 16u || manifest_bytes > pack->file_bytes - 16u) {
        return 0;
    }
    return (manifest_bytes <= (uint64_t)SSIZE_MAX && manifest_bytes <= (uint64_t)SIZE_MAX) ? 1 : 0;
}

static SparkStatus PackParseManifest(
    int32_t fd,
    SparkNamedPack *pack,
    uint64_t manifest_bytes,
    uint32_t alignment)
{
    char *manifest_text = pack_open_manifest_buf((size_t)manifest_bytes);
    uint64_t base;
    uint64_t pad;
    SparkStatus status;
    if (!manifest_text) {
        (void)close(fd);
        return SPARK_STATUS_CAPACITY_EXCEEDED;
    }
    if (PackPread(fd, manifest_text, (size_t)manifest_bytes, (off_t)16) != SPARK_STATUS_OK) {
        pack_free_manifest_buf(manifest_text);
        (void)close(fd);
        return SPARK_STATUS_IO_ERROR;
    }
    (void)close(fd);
    base = 16u + manifest_bytes;
    pad = (alignment - (base % alignment)) % alignment;
    if (pad > UINT64_MAX - base) {
        pack_free_manifest_buf(manifest_text);
        return SPARK_STATUS_VALIDATION_FAILED;
    }
    pack->payload_base = base + pad;
    status = SparkJsonParseText(
        manifest_text, (size_t)manifest_bytes, &pack->private_state->document);
    pack_free_manifest_buf(manifest_text);
    return status;
}

static SparkStatus PackReadManifest(
    const char *path,
    SparkNamedPack *pack,
    uint32_t magic,
    uint32_t version,
    uint32_t alignment)
{
    struct stat stat_buffer;
    uint8_t header[16];
    uint64_t manifest_bytes;
    const int32_t fd = (int32_t)open(path, O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        return SPARK_STATUS_IO_ERROR;
    }
    if (fstat(fd, &stat_buffer) != 0 || stat_buffer.st_size < 0 ||
        PackPread(fd, header, sizeof(header), 0) != SPARK_STATUS_OK) {
        (void)close(fd);
        return SPARK_STATUS_IO_ERROR;
    }
    pack->file_bytes = (uint64_t)stat_buffer.st_size;
    pack->magic = PackLoadDword(header);
    pack->version = PackLoadDword(header + 4u);
    manifest_bytes = PackLoadQword(header + 8u);
    if (!PackHeaderValid(pack, magic, version, manifest_bytes)) {
        (void)close(fd);
        return SPARK_STATUS_VALIDATION_FAILED;
    }
    return PackParseManifest(fd, pack, manifest_bytes, alignment);
}

SparkStatus SparkNamedPackOpen(
    const char *path,
    uint32_t magic,
    uint32_t version,
    uint32_t alignment,
    SparkNamedPack *pack)
{
    SparkStatus status;
    if (!pack || !path || !alignment) {
        return SPARK_STATUS_INVALID_ARGUMENT;
    }
    memset(pack, 0, sizeof(*pack));
    pack->private_state = pack_open_private();
    if (!pack->private_state) {
        return SPARK_STATUS_CAPACITY_EXCEEDED;
    }
    SparkJsonDocumentReset(&pack->private_state->document);
    status = PackReadManifest(path, pack, magic, version, alignment);
    if (status != SPARK_STATUS_OK) {
        SparkNamedPackClose(pack);
        SPARK_RETURN(status);
    }
    return SPARK_STATUS_OK;
}

void SparkNamedPackClose(SparkNamedPack *pack)
{
    if (!pack || !pack->private_state) {
        return;
    }
    SparkJsonDocumentDestroy(&pack->private_state->document);
    pack_close_private(pack->private_state);
    pack->private_state = 0;
}

const SparkJsonDocument *SparkNamedPackDocument(const SparkNamedPack *pack)
{
    return (pack && pack->private_state) ? &pack->private_state->document : 0;
}

static int32_t PackFindTensor(const SparkNamedPack *pack, const char *name)
{
    const SparkJsonDocument *document = &pack->private_state->document;
    const int32_t tensors = SparkJsonFindObjectMember(
        document, SparkJsonGetRootToken(document), "tensors");
    return tensors < 0 ? -1 : SparkJsonFindObjectMember(document, tensors, name);
}

static SparkStatus PackLoadKind(
    const SparkJsonDocument *document,
    int32_t member,
    SparkNamedPackEntry *entry)
{
    const int32_t field = SparkJsonFindObjectMember(document, member, "kind");
    const SparkJsonToken *tok;
    size_t len;
    if (field < 0 || (uint32_t)field >= document->token_count || !document->text) {
        return SPARK_STATUS_VALIDATION_FAILED;
    }
    tok = &document->tokens[field];
    if (tok->type != SPARK_JSON_TOKEN_STRING || tok->end < tok->start) {
        return SPARK_STATUS_VALIDATION_FAILED;
    }
    len = (size_t)(tok->end - tok->start);
    if (len >= sizeof(entry->kind)) {
        return SPARK_STATUS_VALIDATION_FAILED;
    }
    for (size_t i = 0u; i < len; i++) {
        const char ch = document->text[tok->start + i];
        if (ch == '\\') {
            return SPARK_STATUS_VALIDATION_FAILED;
        }
        entry->kind[i] = ch;
    }
    entry->kind[len] = '\0';
    return SPARK_STATUS_OK;
}

static SparkStatus PackLoadShape(
    const SparkJsonDocument *document,
    int32_t member,
    SparkNamedPackEntry *entry)
{
    const int32_t shape = SparkJsonFindObjectMember(document, member, "shape");
    if (shape < 0 || document->tokens[shape].type != SPARK_JSON_TOKEN_ARRAY) {
        return SPARK_STATUS_VALIDATION_FAILED;
    }
    entry->shape_count = SparkJsonGetArrayElementCount(document, shape);
    if (entry->shape_count > SPARK_NAMED_PACK_MAX_SHAPE) {
        return SPARK_STATUS_VALIDATION_FAILED;
    }
    for (uint32_t index = 0u; index < entry->shape_count; index++) {
        const int32_t element = SparkJsonGetArrayElement(document, shape, index);
        if (element < 0 ||
            SparkJsonGetUInt32(document, element, &entry->shape[index]) != SPARK_STATUS_OK) {
            return SPARK_STATUS_VALIDATION_FAILED;
        }
    }
    return SPARK_STATUS_OK;
}

static int32_t PackEntryInRange(const SparkNamedPack *pack, const SparkNamedPackEntry *entry)
{
    uint64_t avail;
    if (pack->payload_base > pack->file_bytes) {
        return 0;
    }
    avail = pack->file_bytes - pack->payload_base;
    if (entry->payload_offset > avail) {
        return 0;
    }
    return entry->bytes <= avail - entry->payload_offset ? 1 : 0;
}

static int32_t PackLoadSpanFields(
    const SparkJsonDocument *document,
    int32_t member,
    SparkNamedPackEntry *entry)
{
    const int32_t off_tok = SparkJsonFindObjectMember(document, member, "offset");
    const int32_t len_tok = SparkJsonFindObjectMember(document, member, "bytes");
    if (off_tok < 0 || len_tok < 0) {
        return 0;
    }
    if (SparkJsonGetUInt64(document, off_tok, &entry->payload_offset) != SPARK_STATUS_OK) {
        return 0;
    }
    return SparkJsonGetUInt64(document, len_tok, &entry->bytes) == SPARK_STATUS_OK;
}

SparkStatus SparkNamedPackEntryLoad(
    const SparkNamedPack *pack,
    const char *name,
    SparkNamedPackEntry *entry)
{
    const SparkJsonDocument *document;
    size_t name_len;
    int32_t member;
    if (!pack || !pack->private_state || !name || !entry) {
        return SPARK_STATUS_INVALID_ARGUMENT;
    }
    name_len = strlen(name);
    if (name_len >= sizeof(entry->name)) {
        return SPARK_STATUS_INVALID_ARGUMENT;
    }
    document = &pack->private_state->document;
    memset(entry, 0, sizeof(*entry));
    memcpy(entry->name, name, name_len + 1u);
    member = PackFindTensor(pack, name);
    if (member < 0) {
        return SPARK_STATUS_NOT_FOUND;
    }
    if (!PackLoadSpanFields(document, member, entry)) {
        return SPARK_STATUS_VALIDATION_FAILED;
    }
    if (PackLoadKind(document, member, entry) != SPARK_STATUS_OK ||
        PackLoadShape(document, member, entry) != SPARK_STATUS_OK ||
        !PackEntryInRange(pack, entry)) {
        return SPARK_STATUS_VALIDATION_FAILED;
    }
    return SPARK_STATUS_OK;
}

static SparkStatus PackRootU32(
    const SparkNamedPack *pack,
    const char *object,
    const char *key,
    uint32_t *value)
{
    const SparkJsonDocument *document;
    int32_t section;
    int32_t token;
    if (!pack || !pack->private_state || !key || !value) {
        return SPARK_STATUS_INVALID_ARGUMENT;
    }
    document = &pack->private_state->document;
    section = SparkJsonFindObjectMember(document, SparkJsonGetRootToken(document), object);
    token = section < 0 ? -1 : SparkJsonFindObjectMember(document, section, key);
    if (token < 0 || SparkJsonGetUInt32(document, token, value) != SPARK_STATUS_OK) {
        return SPARK_STATUS_VALIDATION_FAILED;
    }
    return SPARK_STATUS_OK;
}

SparkStatus SparkPackConfigU32(const SparkNamedPack *pack, const char *key, uint32_t *value)
{
    return PackRootU32(pack, "config", key, value);
}

SparkStatus SparkPackFormatU32(const SparkNamedPack *pack, const char *key, uint32_t *value)
{
    return PackRootU32(pack, "format", key, value);
}

SparkStatus SparkPackTensorU32(
    const SparkNamedPack *pack,
    const char *name,
    const char *object,
    const char *field,
    uint32_t *value)
{
    const SparkJsonDocument *document;
    int32_t member;
    int32_t inner;
    int32_t token;
    if (!pack || !pack->private_state || !name) {
        return SPARK_STATUS_INVALID_ARGUMENT;
    }
    if (!object || !field || !value) {
        return SPARK_STATUS_INVALID_ARGUMENT;
    }
    document = &pack->private_state->document;
    member = PackFindTensor(pack, name);
    if (member < 0) {
        return SPARK_STATUS_NOT_FOUND;
    }
    inner = SparkJsonFindObjectMember(document, member, object);
    token = inner < 0 ? -1 : SparkJsonFindObjectMember(document, inner, field);
    if (token < 0 || SparkJsonGetUInt32(document, token, value) != SPARK_STATUS_OK) {
        return SPARK_STATUS_VALIDATION_FAILED;
    }
    return SPARK_STATUS_OK;
}
