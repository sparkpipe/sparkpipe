#define _DEFAULT_SOURCE
#include <stdio.h>
#include <string.h>
#include <sys/mman.h>
#include "sparkpipe/spark_json.h"
#include "tools/token_prompts.h"

typedef struct {
	size_t b, pad;
} PromptSlab;

static SparkStatus prompt_count_ids(const SparkJsonDocument *d, int32_t l, uint32_t n, size_t *tot)
{
	int32_t e = SparkJsonGetArrayElementFirst(d, l);
	for (uint32_t i = 0u; i < n; i++) {
		int32_t ids = e >= 0 ? SparkJsonFindObjectMember(d, e, "prompt_token_ids") : -1;
		if (SparkJsonFindObjectMember(d, e, "name") < 0 || !SparkJsonTokenIsType(d, ids, SPARK_JSON_TOKEN_ARRAY))
			return SPARK_STATUS_PARSE_ERROR;
		uint32_t m = SparkJsonGetArrayElementCount(d, ids);
		if (!m || (size_t)m > (SIZE_MAX / 4u) - *tot)
			return SPARK_STATUS_PARSE_ERROR;
		*tot += (size_t)m;
		e = SparkJsonGetArrayElementNext(d, l, e);
	}
	return SPARK_STATUS_OK;
}

static SparkStatus prompt_fill(const SparkJsonDocument *d, int32_t o, SparkTokenPrompt *p, uint32_t **cur)
{
	int32_t nm = SparkJsonFindObjectMember(d, o, "name");
	int32_t ids = SparkJsonFindObjectMember(d, o, "prompt_token_ids");
	uint32_t nb = 0u;
	if (SparkJsonDecodeToBuffer(d, nm, p->name, SPARK_TOKEN_PROMPT_NAME_BYTES, &nb) != SPARK_STATUS_OK ||
		strlen(p->name) != nb)
		return SPARK_STATUS_PARSE_ERROR;
	p->count = SparkJsonGetArrayElementCount(d, ids);
	p->tokens = *cur;
	*cur += p->count;
	int32_t e = SparkJsonGetArrayElementFirst(d, ids);
	for (uint32_t i = 0u; i < p->count; i++) {
		if (e < 0 || SparkJsonGetUInt32(d, e, &p->tokens[i]) != SPARK_STATUS_OK)
			return SPARK_STATUS_PARSE_ERROR;
		e = SparkJsonGetArrayElementNext(d, ids, e);
	}
	return SPARK_STATUS_OK;
}

SparkStatus SparkTokenPromptsLoad(const char *path, SparkTokenPrompts *p)
{
	SparkJsonDocument d;
	size_t tot = 0u;
	if (!path || !p)
		return SPARK_STATUS_INVALID_ARGUMENT;
	memset(p, 0, sizeof(*p));
	SparkJsonDocumentReset(&d);
	SparkStatus st = SparkJsonLoadFile(path, &d);
	if (st != SPARK_STATUS_OK)
		return st;
	int32_t r = SparkJsonGetRootToken(&d);
	int32_t l = r >= 0 ? SparkJsonFindObjectMember(&d, r, "prompts") : -1;
	uint32_t n = SparkJsonTokenIsType(&d, l, SPARK_JSON_TOKEN_ARRAY) ? SparkJsonGetArrayElementCount(&d, l) : 0u;
	st = n ? prompt_count_ids(&d, l, n, &tot) : SPARK_STATUS_PARSE_ERROR;
	if (st == SPARK_STATUS_OK) {
		size_t mb = (sizeof(PromptSlab) + (size_t)n * sizeof(SparkTokenPrompt) + tot * 4u + 4095u) & ~(size_t)4095u;
		PromptSlab *s = mmap(0, mb, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
		if (s == MAP_FAILED) {
			st = SPARK_STATUS_CAPACITY_EXCEEDED;
		} else {
			s->b = mb;
			p->prompts = (SparkTokenPrompt *)(s + 1);
			p->count = n;
			uint32_t *cur = (uint32_t *)(p->prompts + n);
			int32_t e = SparkJsonGetArrayElementFirst(&d, l);
			for (uint32_t i = 0u; st == SPARK_STATUS_OK && i < n; i++) {
				st = prompt_fill(&d, e, &p->prompts[i], &cur);
				e = SparkJsonGetArrayElementNext(&d, l, e);
			}
		}
	}
	SparkJsonDocumentDestroy(&d);
	if (st != SPARK_STATUS_OK) {
		fprintf(stderr, "token_prompts: %s is not a {\"prompts\": [{\"name\", \"prompt_token_ids\"}]} file\n", path);
		SparkTokenPromptsFree(p);
	}
	return st;
}

void SparkTokenPromptsFree(SparkTokenPrompts *p)
{
	if (!p)
		return;
	if (p->prompts) {
		PromptSlab *s = ((PromptSlab *)p->prompts) - 1;
		(void)munmap(s, s->b);
	}
	memset(p, 0, sizeof(*p));
}
