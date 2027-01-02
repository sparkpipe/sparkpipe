#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct
{
	const char *path;
	const char *token;
	int min_count;
} GuardSpec;

static char *read_file_text(const char *path)
{
	FILE *stream = fopen(path, "rb");
	if ( stream == NULL )
		return NULL;
	if ( fseek(stream, 0, SEEK_END) != 0 )
	{
		fclose(stream);
		return NULL;
	}
	long length = ftell(stream);
	if ( length < 0 || fseek(stream, 0, SEEK_SET) != 0 )
	{
		fclose(stream);
		return NULL;
	}
	char *buffer = (char *)malloc((size_t)length + 1u);
	if ( buffer == NULL )
	{
		fclose(stream);
		return NULL;
	}
	size_t nread = fread(buffer, 1u, (size_t)length, stream);
	fclose(stream);
	buffer[nread] = '\0';
	return buffer;
}

static int count_occurrences(const char *haystack, const char *needle)
{
	size_t needle_len = strlen(needle);
	if ( needle_len == 0u )
		return 0;
	int count = 0;
	const char *cursor = haystack;
	while ( (cursor = strstr(cursor, needle)) != NULL )
	{
		count++;
		cursor += needle_len;
	}
	return count;
}

static int verify_guard(const GuardSpec *spec)
{
	char *content = read_file_text(spec->path);
	if ( content == NULL )
	{
		fprintf(stderr, "FAIL unable to read %s\n", spec->path);
		return 1;
	}
	int found = count_occurrences(content, spec->token);
	free(content);
	if ( found < spec->min_count )
	{
		fprintf(stderr, "FAIL IT-03 guard missing in %s: %s (%d < %d)\n",
			spec->path, spec->token, found, spec->min_count);
		return 1;
	}
	return 0;
}

int main(void)
{
	static const GuardSpec specs[] = {
		{"inference/kernels/metal/recurrent.metal", "state_slot >= p.state_slots", 3},
		{"inference/kernels/metal/indexer.metal", "sequence < p.table_sequences", 1},
		{"inference/kernels/metal/indexer.metal", "state_slot >= p.state_slots", 1},
		{"inference/kernels/metal/attention.metal", "sequence < table_sequences", 1},
		{"inference/kernels/metal/ngram.metal", "state_slot >= p.state_slots", 2},
		{"inference/kernels/metal/elementwise.metal", "state_slot >= p.state_slots", 3},
	};
	size_t spec_count = sizeof(specs) / sizeof(specs[0]);
	for ( size_t index = 0u; index < spec_count; index++ )
	{
		if ( verify_guard(&specs[index]) != 0 )
			return 1;
	}
	printf("PASS test_metal_it03_bounds (%zu shader guards verified)\n", spec_count);
	return 0;
}
