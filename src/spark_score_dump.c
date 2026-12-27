#include "sparkpipe/spark_score_dump.h"

#include <errno.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include "sparkpipe/spark_sha256.h"

#define SPARK_SCORE_DUMP_ROWS_MAGIC "SPSCORE1"
#define SPARK_SCORE_DUMP_TIER2_OUT_MAGIC "SPSCORT2"
#define SPARK_SCORE_DUMP_PROBE_MAGIC "SPPROBE1"
#define SPARK_SCORE_DUMP_TIER2_MAGIC "SPTIER21"
#define SPARK_SCORE_DUMP_TABLE_ENTRY_FIXED_BYTES 16u

uint64_t SparkScoreDumpKeyNext(uint64_t previous, uint32_t token) {
    uint64_t hash = previous;
    for (uint32_t index = 0u; index < 4u; index++) {
        hash ^= (uint64_t)((token >> (8u * index)) & 0xffu);
        hash *= SPARK_SCORE_DUMP_KEY_PRIME;
    }
    return hash;
}

SparkStatus SparkScoreDumpShard(uint32_t vocabulary, uint32_t tp_degree, uint32_t tp_rank, uint32_t *begin,
                                uint32_t *end) {
    if (begin == NULL || end == NULL || tp_degree == 0u || tp_rank >= tp_degree) {
        return SPARK_STATUS_INVALID_ARGUMENT;
    }
    if (vocabulary == 0u || vocabulary % tp_degree != 0u) {
        return SPARK_STATUS_INVALID_ARGUMENT;
    }
    uint32_t width = vocabulary / tp_degree;
    *begin = tp_rank * width;
    *end = *begin + width;
    return SPARK_STATUS_OK;
}

static void sd_free_keys(SparkScoreDumpKeys *keys) {
    free(keys->keys);
    free(keys->known);
    free(keys->sequences);
    memset(keys, 0, sizeof(*keys));
}

static SparkStatus sd_alloc_keys(SparkScoreDumpKeys *keys, uint32_t slot_count, uint32_t position_count) {
    keys->keys = (uint64_t *)calloc((size_t)slot_count * position_count, sizeof(uint64_t));
    keys->known = (uint32_t *)calloc(slot_count, sizeof(uint32_t));
    keys->sequences = (uint64_t *)calloc(slot_count, sizeof(uint64_t));
    if (keys->keys == NULL || keys->known == NULL || keys->sequences == NULL) {
        sd_free_keys(keys);
        return SPARK_STATUS_CAPACITY_EXCEEDED;
    }
    return SPARK_STATUS_OK;
}

SparkStatus SparkScoreDumpKeysInitialize(SparkScoreDumpKeys *keys, uint32_t slot_count, uint32_t position_count) {
    if (keys == NULL || slot_count == 0u || position_count == 0u) {
        return SPARK_STATUS_INVALID_ARGUMENT;
    }
    memset(keys, 0, sizeof(*keys));
    SparkStatus status = sd_alloc_keys(keys, slot_count, position_count);
    if (status != SPARK_STATUS_OK) {
        return status;
    }
    keys->slot_count = slot_count;
    keys->position_count = position_count;
    return SPARK_STATUS_OK;
}

void SparkScoreDumpKeysDestroy(SparkScoreDumpKeys *keys) {
    if (keys == NULL) {
        return;
    }
    sd_free_keys(keys);
}

uint32_t SparkScoreKeysStep(SparkScoreDumpKeys *keys, const SparkScoreKeyStep *step) {
    if (keys == NULL || step == NULL || step->key_out == NULL || keys->keys == NULL) {
        return 0u;
    }
    if (step->slot >= keys->slot_count || step->position >= keys->position_count) {
        return 0u;
    }
    uint64_t *row = keys->keys + (uint64_t)step->slot * keys->position_count;
    uint64_t previous = SPARK_SCORE_DUMP_KEY_SEED;
    if (step->position != 0u) {
        if (step->position > keys->known[step->slot] || keys->sequences[step->slot] != step->sequence_id) {
            keys->known[step->slot] = 0u;
            keys->sequences[step->slot] = step->sequence_id;
            return 0u;
        }
        previous = row[step->position - 1u];
    }
    row[step->position] = SparkScoreDumpKeyNext(previous, step->token);
    keys->known[step->slot] = step->position + 1u;
    keys->sequences[step->slot] = step->sequence_id;
    *step->key_out = row[step->position];
    return 1u;
}

static uint64_t sd_read_quad(const uint8_t *bytes) {
    uint64_t value = 0u;
    memcpy(&value, bytes, sizeof(value));
    return value;
}

static uint32_t sd_read_word(const uint8_t *bytes) {
    uint32_t value = 0u;
    memcpy(&value, bytes, sizeof(value));
    return value;
}

static int32_t sd_entry_cmp(uint64_t key_a, uint32_t pos_a, uint64_t key_b, uint32_t pos_b) {
    if (key_a != key_b) {
        return key_a < key_b ? -1 : 1;
    }
    if (pos_a != pos_b) {
        return pos_a < pos_b ? -1 : 1;
    }
    return 0;
}

static void sd_free_table(SparkScoreDumpTable *table) {
    free(table->bytes);
    memset(table, 0, sizeof(*table));
}

void SparkScoreDumpTableDestroy(SparkScoreDumpTable *table) {
    if (table == NULL) {
        return;
    }
    sd_free_table(table);
}

static SparkStatus sd_alloc_read(const char *path, uint8_t **bytes_out, uint64_t *count_out) {
    FILE *file = fopen(path, "rb");
    if (file == NULL) {
        return SPARK_STATUS_NOT_FOUND;
    }
    if (fseek(file, 0, SEEK_END) != 0) {
        fclose(file);
        return SPARK_STATUS_IO_ERROR;
    }
    int64_t length = (int64_t)ftell(file);
    if (length < 0 || fseek(file, 0, SEEK_SET) != 0) {
        fclose(file);
        return SPARK_STATUS_IO_ERROR;
    }
    size_t alloc_bytes = length > 0 ? (size_t)length : 1u;
    uint8_t *bytes = (uint8_t *)malloc(alloc_bytes);
    if (bytes == NULL) {
        fclose(file);
        return SPARK_STATUS_CAPACITY_EXCEEDED;
    }
    if (length > 0 && fread(bytes, 1u, (size_t)length, file) != (size_t)length) {
        free(bytes);
        fclose(file);
        return SPARK_STATUS_IO_ERROR;
    }
    fclose(file);
    *bytes_out = bytes;
    *count_out = (uint64_t)length;
    return SPARK_STATUS_OK;
}

static SparkStatus sd_parse_table_hdr(const char *magic, uint32_t require_ids, SparkScoreDumpTable *table) {
    SparkScoreDumpProbeHeader header;
    if (table->byte_count < sizeof(header)) {
        return SPARK_STATUS_SCHEMA_ERROR;
    }
    memcpy(&header, table->bytes, sizeof(header));
    if (memcmp(header.magic, magic, sizeof(header.magic)) != 0 || header.version != SPARK_SCORE_DUMP_VERSION) {
        return SPARK_STATUS_SCHEMA_ERROR;
    }
    if ((require_ids != 0u) != (header.id_width != 0u) || header.id_width > 4096u) {
        return SPARK_STATUS_SCHEMA_ERROR;
    }
    table->id_width = header.id_width;
    table->entry_bytes = SPARK_SCORE_DUMP_TABLE_ENTRY_FIXED_BYTES + 4u * header.id_width;
    table->entry_count = header.entry_count;
    uint64_t expected = sizeof(header) + table->entry_count * table->entry_bytes;
    if (table->entry_count > (table->byte_count / table->entry_bytes) || expected != table->byte_count) {
        return SPARK_STATUS_SCHEMA_ERROR;
    }
    return SPARK_STATUS_OK;
}

static SparkStatus sd_check_table_entries(const SparkScoreDumpTable *table) {
    size_t hdr_bytes = sizeof(SparkScoreDumpProbeHeader);
    for (uint64_t index = 0u; index < table->entry_count; index++) {
        const uint8_t *entry = table->bytes + hdr_bytes + index * table->entry_bytes;
        if (sd_read_word(entry + 12u) > table->id_width) {
            return SPARK_STATUS_SCHEMA_ERROR;
        }
        if (index > 0u) {
            const uint8_t *prev = entry - table->entry_bytes;
            int32_t cmp = sd_entry_cmp(
                sd_read_quad(prev), sd_read_word(prev + 8u), sd_read_quad(entry), sd_read_word(entry + 8u));
            if (cmp >= 0) {
                return SPARK_STATUS_SCHEMA_ERROR;
            }
        }
    }
    return SPARK_STATUS_OK;
}

SparkStatus SparkScoreDumpTableLoad(const char *path, const char *magic, uint32_t require_ids,
                                    SparkScoreDumpTable *table) {
    if (path == NULL || magic == NULL || table == NULL) {
        return SPARK_STATUS_INVALID_ARGUMENT;
    }
    memset(table, 0, sizeof(*table));
    SparkStatus status = sd_alloc_read(path, &table->bytes, &table->byte_count);
    if (status != SPARK_STATUS_OK) {
        return status;
    }
    status = sd_parse_table_hdr(magic, require_ids, table);
    if (status == SPARK_STATUS_OK) {
        status = sd_check_table_entries(table);
    }
    if (status == SPARK_STATUS_OK) {
        SparkSha256Context sha;
        SparkSha256Initialize(&sha);
        SparkSha256Update(&sha, table->bytes, (size_t)table->byte_count);
        SparkSha256Finalize(&sha, table->sha256);
        return SPARK_STATUS_OK;
    }
    sd_free_table(table);
    return status;
}

const uint32_t *SparkScoreDumpTableFind(const SparkScoreDumpTable *table, uint64_t key, uint32_t position,
                                        uint32_t *id_count) {
    if (table == NULL || table->bytes == NULL) {
        return NULL;
    }
    uint64_t low = 0u;
    uint64_t high = table->entry_count;
    while (low < high) {
        uint64_t middle = low + (high - low) / 2u;
        const uint8_t *entry = table->bytes + sizeof(SparkScoreDumpProbeHeader) + middle * table->entry_bytes;
        int32_t order = sd_entry_cmp(sd_read_quad(entry), sd_read_word(entry + 8u), key, position);
        if (order == 0) {
            if (id_count != NULL) {
                *id_count = sd_read_word(entry + 12u);
            }
            return (const uint32_t *)(const void *)(entry + SPARK_SCORE_DUMP_TABLE_ENTRY_FIXED_BYTES);
        }
        if (order < 0) {
            low = middle + 1u;
        } else {
            high = middle;
        }
    }
    return NULL;
}

static SparkStatus sd_create_file(const char *directory, const char *name, uint32_t rank, char *path, FILE **file) {
    int32_t written = snprintf(path, SPARK_SCORE_DUMP_PATH_BYTES, "%s/%s.r%02u.bin", directory, name, rank);
    if (written <= 0 || (size_t)written >= SPARK_SCORE_DUMP_PATH_BYTES) {
        return SPARK_STATUS_INVALID_ARGUMENT;
    }
    int32_t descriptor = open(path, O_WRONLY | O_CREAT | O_EXCL, 0640);
    if (descriptor < 0) {
        return errno == EEXIST ? SPARK_STATUS_DUPLICATE : SPARK_STATUS_IO_ERROR;
    }
    *file = fdopen(descriptor, "wb");
    if (*file == NULL) {
        close(descriptor);
        return SPARK_STATUS_IO_ERROR;
    }
    return SPARK_STATUS_OK;
}

static SparkStatus sd_write_all(FILE *file, const void *bytes, size_t count) {
    if (count == 0u) {
        return SPARK_STATUS_OK;
    }
    return fwrite(bytes, 1u, count, file) == count ? SPARK_STATUS_OK : SPARK_STATUS_IO_ERROR;
}

static void sd_release_writer(SparkScoreDumpWriter *writer) {
    if (writer->rows != NULL) {
        fclose(writer->rows);
    }
    if (writer->tier2 != NULL) {
        fclose(writer->tier2);
    }
    writer->rows = NULL;
    writer->tier2 = NULL;
    sd_free_table(&writer->probes);
    sd_free_table(&writer->tier2_rows);
    sd_free_keys(&writer->keys);
}

static SparkStatus sd_open_tables(const SparkScoreDumpConfig *config, SparkScoreDumpWriter *writer) {
    SparkStatus status = SparkScoreDumpKeysInitialize(&writer->keys, config->slot_count, config->position_count);
    if (status != SPARK_STATUS_OK) {
        return status;
    }
    if (config->probe_path != NULL) {
        status = SparkScoreDumpTableLoad(config->probe_path, SPARK_SCORE_DUMP_PROBE_MAGIC, 1u, &writer->probes);
        if (status != SPARK_STATUS_OK) {
            return status;
        }
        memcpy(writer->header.probe_sha256, writer->probes.sha256, sizeof(writer->header.probe_sha256));
    }
    if (config->tier2_path != NULL) {
        status = SparkScoreDumpTableLoad(config->tier2_path, SPARK_SCORE_DUMP_TIER2_MAGIC, 0u, &writer->tier2_rows);
        if (status != SPARK_STATUS_OK) {
            return status;
        }
        memcpy(writer->header.tier2_sha256, writer->tier2_rows.sha256, sizeof(writer->header.tier2_sha256));
        writer->header.tier2 = 1u;
    }
    return SPARK_STATUS_OK;
}

static SparkStatus sd_open_outputs(const SparkScoreDumpConfig *config, SparkScoreDumpWriter *writer,
                                   uint32_t *created_rows, uint32_t *created_tier2) {
    SparkStatus status = sd_create_file(config->directory, "score", config->tp_rank, writer->rows_path, &writer->rows);
    if (status != SPARK_STATUS_OK) {
        return status;
    }
    *created_rows = 1u;
    status = sd_write_all(writer->rows, &writer->header, sizeof(writer->header));
    if (status != SPARK_STATUS_OK || writer->header.tier2 == 0u) {
        return status;
    }
    status = sd_create_file(config->directory, "tier2", config->tp_rank, writer->tier2_path, &writer->tier2);
    if (status != SPARK_STATUS_OK) {
        return status;
    }
    *created_tier2 = 1u;
    SparkScoreDumpFileHeader tier2_header = writer->header;
    memcpy(tier2_header.magic, SPARK_SCORE_DUMP_TIER2_OUT_MAGIC, sizeof(tier2_header.magic));
    return sd_write_all(writer->tier2, &tier2_header, sizeof(tier2_header));
}

SparkStatus SparkScoreDumpOpen(const SparkScoreDumpConfig *config, SparkScoreDumpWriter *writer) {
    struct stat info;
    if (config == NULL || writer == NULL || config->directory == NULL || config->directory[0] == '\0') {
        return SPARK_STATUS_INVALID_ARGUMENT;
    }
    if (config->hidden_dimension == 0u) {
        return SPARK_STATUS_INVALID_ARGUMENT;
    }
    memset(writer, 0, sizeof(*writer));
    if (stat(config->directory, &info) != 0 || !S_ISDIR(info.st_mode)) {
        return SPARK_STATUS_NOT_FOUND;
    }
    memcpy(writer->header.magic, SPARK_SCORE_DUMP_ROWS_MAGIC, sizeof(writer->header.magic));
    writer->header.version = SPARK_SCORE_DUMP_VERSION;
    writer->header.header_bytes = (uint32_t)sizeof(writer->header);
    writer->header.tp_rank = config->tp_rank;
    writer->header.tp_degree = config->tp_degree;
    writer->header.vocabulary = config->vocabulary;
    writer->header.hidden_dimension = config->hidden_dimension;
    writer->header.top_k = SPARK_SCORE_DUMP_TOP_K;
    if (config->arm_digest != NULL) {
        memcpy(writer->header.arm_digest, config->arm_digest, sizeof(writer->header.arm_digest));
    }
    SparkStatus status = SparkScoreDumpShard(config->vocabulary, config->tp_degree, config->tp_rank,
                                             &writer->header.shard_begin, &writer->header.shard_end);
    if (status == SPARK_STATUS_OK && writer->header.shard_end - writer->header.shard_begin < SPARK_SCORE_DUMP_TOP_K) {
        status = SPARK_STATUS_INVALID_ARGUMENT;
    }
    if (status == SPARK_STATUS_OK) {
        status = sd_open_tables(config, writer);
    }
    uint32_t created_rows = 0u;
    uint32_t created_tier2 = 0u;
    if (status == SPARK_STATUS_OK) {
        status = sd_open_outputs(config, writer, &created_rows, &created_tier2);
    }
    writer->end.record_kind = SPARK_SCORE_DUMP_RECORD_END;
    if (status != SPARK_STATUS_OK) {
        sd_release_writer(writer);
        if (created_rows != 0u) {
            (void)unlink(writer->rows_path);
        }
        if (created_tier2 != 0u) {
            (void)unlink(writer->tier2_path);
        }
    }
    return status;
}

SparkStatus SparkScoreDumpWriteRow(SparkScoreDumpWriter *writer, const SparkScoreDumpRowRecord *row,
                                   const uint32_t *probe_ids, const float *probe_logits) {
    if (writer == NULL || writer->rows == NULL || row == NULL || row->record_kind != SPARK_SCORE_DUMP_RECORD_ROW) {
        return SPARK_STATUS_INVALID_ARGUMENT;
    }
    if (row->probe_count != 0u && (probe_ids == NULL || probe_logits == NULL)) {
        return SPARK_STATUS_INVALID_ARGUMENT;
    }
    if (writer->failed != 0u) {
        return SPARK_STATUS_IO_ERROR;
    }
    SparkStatus status = sd_write_all(writer->rows, row, sizeof(*row));
    for (uint32_t index = 0u; status == SPARK_STATUS_OK && index < row->probe_count; index++) {
        status = sd_write_all(writer->rows, probe_ids + index, sizeof(uint32_t));
        if (status == SPARK_STATUS_OK) {
            status = sd_write_all(writer->rows, probe_logits + index, sizeof(float));
        }
    }
    if (status != SPARK_STATUS_OK) {
        writer->failed = 1u;
        return status;
    }
    writer->end.row_count++;
    if ((row->flags & SPARK_SCORE_DUMP_ROW_KEY_VALID) == 0u) {
        writer->end.keyless_row_count++;
    }
    if ((row->flags & SPARK_SCORE_DUMP_ROW_PROBED) != 0u) {
        writer->end.probed_row_count++;
    }
    if ((row->flags & SPARK_SCORE_DUMP_ROW_NONFINITE) != 0u) {
        writer->end.nonfinite_row_count++;
    }
    return SPARK_STATUS_OK;
}

SparkStatus SparkScoreWriteTier(SparkScoreDumpWriter *writer, uint64_t key, uint32_t position,
                                     const float *logits) {
    if (writer == NULL || writer->tier2 == NULL || logits == NULL) {
        return SPARK_STATUS_INVALID_ARGUMENT;
    }
    if (writer->failed != 0u) {
        return SPARK_STATUS_IO_ERROR;
    }
    uint32_t width = writer->header.shard_end - writer->header.shard_begin;
    SparkStatus status = sd_write_all(writer->tier2, &key, sizeof(key));
    if (status == SPARK_STATUS_OK) {
        status = sd_write_all(writer->tier2, &position, sizeof(position));
    }
    if (status == SPARK_STATUS_OK) {
        status = sd_write_all(writer->tier2, &width, sizeof(width));
    }
    if (status == SPARK_STATUS_OK) {
        status = sd_write_all(writer->tier2, logits, (size_t)width * sizeof(float));
    }
    if (status == SPARK_STATUS_OK) {
        writer->end.tier2_row_count++;
    } else {
        writer->failed = 1u;
    }
    return status;
}

void SparkScoreDumpFail(SparkScoreDumpWriter *writer) {
    if (writer != NULL) {
        writer->failed = 1u;
    }
}

void SparkScoreDumpNoteWave(SparkScoreDumpWriter *writer, uint32_t skipped) {
    if (writer == NULL) {
        return;
    }
    if (skipped != 0u) {
        writer->end.skipped_wave_count++;
    } else {
        writer->end.wave_count++;
    }
}

SparkStatus SparkScoreDumpClose(SparkScoreDumpWriter *writer) {
    if (writer == NULL || writer->rows == NULL) {
        return SPARK_STATUS_INVALID_ARGUMENT;
    }
    if (writer->failed != 0u) {
        sd_release_writer(writer);
        return SPARK_STATUS_IO_ERROR;
    }
    SparkStatus status = sd_write_all(writer->rows, &writer->end, sizeof(writer->end));
    if (status == SPARK_STATUS_OK && (fflush(writer->rows) != 0 || fsync(fileno(writer->rows)) != 0)) {
        status = SPARK_STATUS_IO_ERROR;
    }
    if (status == SPARK_STATUS_OK && writer->tier2 != NULL) {
        if (fflush(writer->tier2) != 0 || fsync(fileno(writer->tier2)) != 0) {
            status = SPARK_STATUS_IO_ERROR;
        }
    }
    sd_release_writer(writer);
    return status;
}
