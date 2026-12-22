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
	uint8_t *out = (uint8_t *)dst;
	for (size_t done = 0u; done < bytes; ) {
		const size_t rem = bytes - done;
		const size_t chunk = rem > (size_t)INT_MAX ? (size_t)INT_MAX : rem;
		ssize_t got = pread(fd, out + done, chunk, offset + (off_t)done);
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

static int32_t PackHeaderValid(const SparkNamedPack *pack, uint32_t magic, uint32_t version,
	uint64_t manifest_bytes)
{
	if (pack->magic != magic || pack->version != version || manifest_bytes == 0u) {
		return 0;
	}
	if (pack->file_bytes < 16u || manifest_bytes > pack->file_bytes - 16u) {
		return 0;
	}
	return (manifest_bytes <= (uint64_t)SSIZE_MAX && manifest_bytes <= (uint64_t)SIZE_MAX) ? 1 : 0;
}

static SparkStatus PackParseManifest(int32_t fd, SparkNamedPack *pack, uint64_t manifest_bytes,
	uint32_t alignment)
{
	char *manifest_text = (char *)malloc((size_t)manifest_bytes);
	if (manifest_text == 0) {
		(void)close(fd);
		return SPARK_STATUS_CAPACITY_EXCEEDED;
	}
	if (PackPread(fd, manifest_text, (size_t)manifest_bytes, (off_t)16) != SPARK_STATUS_OK) {
		free(manifest_text);
		(void)close(fd);
		return SPARK_STATUS_IO_ERROR;
	}
	(void)close(fd);
	uint64_t base = 16u + manifest_bytes;
	uint64_t pad = (alignment - (base % alignment)) % alignment;
	if (pad > UINT64_MAX - base) {
		free(manifest_text);
		return SPARK_STATUS_VALIDATION_FAILED;
	}
	pack->payload_base = base + pad;
	SparkStatus status = SparkJsonParseText(manifest_text, (size_t)manifest_bytes,
		&pack->private_state->document);
	free(manifest_text);
	return status;
}

static SparkStatus PackReadManifest(const char *path, SparkNamedPack *pack, uint32_t magic,
	uint32_t version, uint32_t alignment)
{
	struct stat stat_buffer;
	uint8_t header[16];
	int32_t fd = (int32_t)open(path, O_RDONLY);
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
	uint64_t manifest_bytes = PackLoadQword(header + 8u);
	if (!PackHeaderValid(pack, magic, version, manifest_bytes)) {
		(void)close(fd);
		return SPARK_STATUS_VALIDATION_FAILED;
	}
	return PackParseManifest(fd, pack, manifest_bytes, alignment);
}

SparkStatus SparkNamedPackOpen(const char *path, uint32_t magic, uint32_t version,
	uint32_t alignment, SparkNamedPack *pack)
{
	if (pack == 0 || path == 0 || alignment == 0u) {
		return SPARK_STATUS_INVALID_ARGUMENT;
	}
	memset(pack, 0, sizeof(*pack));
	pack->private_state = (struct SparkNamedPackPrivate *)calloc(1u, sizeof(*pack->private_state));
	if (pack->private_state == 0) {
		return SPARK_STATUS_CAPACITY_EXCEEDED;
	}
	SparkJsonDocumentReset(&pack->private_state->document);
	SparkStatus status = PackReadManifest(path, pack, magic, version, alignment);
	if (status != SPARK_STATUS_OK) {
		SparkNamedPackClose(pack);
		SPARK_RETURN(status);
	}
	return SPARK_STATUS_OK;
}

void SparkNamedPackClose(SparkNamedPack *pack)
{
	if (pack == 0 || pack->private_state == 0) {
		return;
	}
	SparkJsonDocumentDestroy(&pack->private_state->document);
	free(pack->private_state);
	pack->private_state = 0;
}

const SparkJsonDocument *SparkNamedPackDocument(const SparkNamedPack *pack)
{
	return pack != 0 && pack->private_state != 0 ? &pack->private_state->document : 0;
}

static int32_t PackFindTensor(const SparkNamedPack *pack, const char *name)
{
	const SparkJsonDocument *document = &pack->private_state->document;
	int32_t tensors = SparkJsonFindObjectMember(document, SparkJsonGetRootToken(document), "tensors");
	return tensors < 0 ? -1 : SparkJsonFindObjectMember(document, tensors, name);
}

static SparkStatus PackLoadKind(const SparkJsonDocument *document, int32_t member,
	SparkNamedPackEntry *entry)
{
	char *kind = 0;
	int32_t field = SparkJsonFindObjectMember(document, member, "kind");
	if (field < 0 || SparkJsonCopyString(document, field, &kind) != SPARK_STATUS_OK) {
		return SPARK_STATUS_VALIDATION_FAILED;
	}
	size_t len = strlen(kind);
	if (len >= sizeof(entry->kind)) {
		free(kind);
		return SPARK_STATUS_VALIDATION_FAILED;
	}
	memcpy(entry->kind, kind, len + 1u);
	free(kind);
	return SPARK_STATUS_OK;
}

static SparkStatus PackLoadShape(const SparkJsonDocument *document, int32_t member,
	SparkNamedPackEntry *entry)
{
	int32_t shape = SparkJsonFindObjectMember(document, member, "shape");
	if (shape < 0) {
		return SPARK_STATUS_VALIDATION_FAILED;
	}
	entry->shape_count = SparkJsonGetArrayElementCount(document, shape);
	if (entry->shape_count > SPARK_NAMED_PACK_MAX_SHAPE) {
		return SPARK_STATUS_VALIDATION_FAILED;
	}
	for (uint32_t index = 0u; index < entry->shape_count; index++) {
		int32_t element = SparkJsonGetArrayElement(document, shape, index);
		if (element < 0 || SparkJsonGetUInt32(document, element, &entry->shape[index]) != SPARK_STATUS_OK) {
			return SPARK_STATUS_VALIDATION_FAILED;
		}
	}
	return SPARK_STATUS_OK;
}

static int32_t PackEntryInRange(const SparkNamedPack *pack, const SparkNamedPackEntry *entry)
{
	if (pack->payload_base > pack->file_bytes) {
		return 0;
	}
	uint64_t avail = pack->file_bytes - pack->payload_base;
	if (entry->payload_offset > avail) {
		return 0;
	}
	return entry->bytes <= avail - entry->payload_offset ? 1 : 0;
}

SparkStatus SparkNamedPackEntryLoad(const SparkNamedPack *pack, const char *name,
	SparkNamedPackEntry *entry)
{
	if (pack == 0 || pack->private_state == 0 || name == 0 || entry == 0) {
		return SPARK_STATUS_INVALID_ARGUMENT;
	}
	size_t name_len = strlen(name);
	if (name_len >= sizeof(entry->name)) {
		return SPARK_STATUS_INVALID_ARGUMENT;
	}
	const SparkJsonDocument *document = &pack->private_state->document;
	memset(entry, 0, sizeof(*entry));
	memcpy(entry->name, name, name_len + 1u);
	int32_t member = PackFindTensor(pack, name);
	if (member < 0) {
		return SPARK_STATUS_NOT_FOUND;
	}
	int32_t off_tok = SparkJsonFindObjectMember(document, member, "offset");
	int32_t len_tok = SparkJsonFindObjectMember(document, member, "bytes");
	if (off_tok < 0 || SparkJsonGetUInt64(document, off_tok, &entry->payload_offset) != SPARK_STATUS_OK ||
		len_tok < 0 || SparkJsonGetUInt64(document, len_tok, &entry->bytes) != SPARK_STATUS_OK) {
		return SPARK_STATUS_VALIDATION_FAILED;
	}
	if (PackLoadKind(document, member, entry) != SPARK_STATUS_OK ||
		PackLoadShape(document, member, entry) != SPARK_STATUS_OK ||
		!PackEntryInRange(pack, entry)) {
		return SPARK_STATUS_VALIDATION_FAILED;
	}
	return SPARK_STATUS_OK;
}

static SparkStatus PackRootU32(const SparkNamedPack *pack, const char *object, const char *key,
	uint32_t *value)
{
	if (pack == 0 || pack->private_state == 0 || key == 0 || value == 0) {
		return SPARK_STATUS_INVALID_ARGUMENT;
	}
	const SparkJsonDocument *document = &pack->private_state->document;
	int32_t section = SparkJsonFindObjectMember(document, SparkJsonGetRootToken(document), object);
	int32_t token = section < 0 ? -1 : SparkJsonFindObjectMember(document, section, key);
	if (token < 0 || SparkJsonGetUInt32(document, token, value) != SPARK_STATUS_OK) {
		return SPARK_STATUS_VALIDATION_FAILED;
	}
	return SPARK_STATUS_OK;
}

SparkStatus SparkNamedPackConfigU32(const SparkNamedPack *pack, const char *key, uint32_t *value)
{
	return PackRootU32(pack, "config", key, value);
}

SparkStatus SparkNamedPackFormatU32(const SparkNamedPack *pack, const char *key, uint32_t *value)
{
	return PackRootU32(pack, "format", key, value);
}

SparkStatus SparkNamedPackTensorFieldU32(const SparkNamedPack *pack, const char *name,
	const char *object, const char *field, uint32_t *value)
{
	if (pack == 0 || pack->private_state == 0 || name == 0) {
		return SPARK_STATUS_INVALID_ARGUMENT;
	}
	if (object == 0 || field == 0 || value == 0) {
		return SPARK_STATUS_INVALID_ARGUMENT;
	}
	const SparkJsonDocument *document = &pack->private_state->document;
	int32_t member = PackFindTensor(pack, name);
	if (member < 0) {
		return SPARK_STATUS_NOT_FOUND;
	}
	int32_t inner = SparkJsonFindObjectMember(document, member, object);
	int32_t token = inner < 0 ? -1 : SparkJsonFindObjectMember(document, inner, field);
	if (token < 0 || SparkJsonGetUInt32(document, token, value) != SPARK_STATUS_OK) {
		return SPARK_STATUS_VALIDATION_FAILED;
	}
	return SPARK_STATUS_OK;
}
