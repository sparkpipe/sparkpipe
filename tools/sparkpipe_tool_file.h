#ifndef SPARKPIPE_TOOL_FILE_H
#define SPARKPIPE_TOOL_FILE_H

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

static inline char *tool_file_alloc(size_t bytes)
{
	return (char *)malloc(bytes);
}

static inline void tool_file_free(char *text)
{
	free(text);
}

static inline char *SparkToolReadWholeFile(const char *path, uint32_t *text_bytes_out)
{
	FILE *file;
	int64_t file_bytes;
	char *text;
	size_t read_bytes;

	if (path == 0 || text_bytes_out == 0) {
		return 0;
	}
	*text_bytes_out = 0u;
	file = fopen(path, "rb");
	if (file == 0) {
		return 0;
	}
	if (fseek(file, 0, SEEK_END) != 0) {
		fclose(file);
		return 0;
	}
	file_bytes = (int64_t)ftell(file);
	if (file_bytes < 0 || (uint64_t)file_bytes > UINT32_MAX || fseek(file, 0, SEEK_SET) != 0) {
		fclose(file);
		return 0;
	}
	text = tool_file_alloc((size_t)file_bytes + 1u);
	if (text == 0) {
		fclose(file);
		return 0;
	}
	read_bytes = fread(text, 1u, (size_t)file_bytes, file);
	fclose(file);
	if (read_bytes != (size_t)file_bytes) {
		tool_file_free(text);
		return 0;
	}
	text[file_bytes] = '\0';
	*text_bytes_out = (uint32_t)file_bytes;
	return text;
}

#endif
