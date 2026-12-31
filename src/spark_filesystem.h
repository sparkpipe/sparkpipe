#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "sparkpipe/spark_status.h"

#define SPARK_INTERNAL_PATH_BYTES 4096u

void SparkSetError(char *error_buffer, uint32_t error_buffer_bytes, const char *format, ...);
SparkStatus SparkReadEntireFile(const char *path, char **data, size_t *data_bytes);
SparkStatus SparkWriteFdAll(int32_t fd, const uint8_t *data, size_t data_bytes);
SparkStatus SparkWriteEntireFile(const char *path, const void *data, size_t data_bytes);
SparkStatus SparkWriteEntireFileAtomically(const char *path, const void *data, size_t data_bytes);
SparkStatus SparkCopyFile(const char *source_path, const char *destination_path);
SparkStatus SparkCreateDirectories(const char *path);
bool SparkPathRealDirTree(const char *path);
#define SparkPathIsRealDirectoryTree SparkPathRealDirTree
SparkStatus SparkRemoveDirectoryTree(const char *path);
SparkStatus SparkJoinPath(const char *left, const char *right, char *path, uint32_t path_bytes);
bool SparkPathIsNormalized(const char *path, bool absolute);
SparkStatus SparkResolveRuntimePath(const char *runtime_root, const char *relative_path, char *path,
	uint32_t path_bytes);
bool SparkPathExists(const char *path);
SparkStatus SparkRunProcess(const char *executable, char *const arguments[], int32_t *exit_code);
SparkStatus SparkCopyString(char *destination, uint32_t destination_bytes, const char *source);
bool SparkCIdentifierIsValid(const char *identifier, bool allow_empty);
