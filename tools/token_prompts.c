#include <stdio.h>
#include <string.h>
#include <sys/mman.h>

#include "sparkpipe/spark_json.h"
#include "tools/token_prompts.h"

static void *prompt_map(size_t n)
{
	void *m = mmap(0, n ? n : 1, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
	return m == MAP_FAILED ? 0 : m;
}

static int32_t prompt_copy_name(const SparkJsonDocument *doc, int32_t idx, char *dst)
{
	if (!SparkJsonTokenIsType(doc, idx, SPARK_JSON_TOKEN_STRING))
		return 0;
	const SparkJsonToken *t = &doc->tokens[idx];
	size_t len = (size_t)(t->end - t->start);
	const char *src = doc->text + t->start;
	size_t di = 0;
	for (size_t si = 0; si < len; ) {
		char c = src[si++];
		if (c == '\\') {
			static const char ki[] = "\"\\/bfnrt", ko[] = "\"\\/\b\f\n\r\t";
			const char *h = (si < len && src[si]) ? strchr(ki, src[si++]) : 0;
			if (!h)
				return 0;
			c = ko[h - ki];
		}
		if (di + 1 >= SPARK_TOKEN_PROMPT_NAME_BYTES)
			return 0;
		dst[di++] = c;
	}
	dst[di] = 0;
	return 1;
}

static SparkStatus prompt_load_one(const SparkJsonDocument *doc, int32_t obj, SparkTokenPrompt *p)
{
	int32_t name = SparkJsonFindObjectMember(doc, obj, "name");
	int32_t toks = SparkJsonFindObjectMember(doc, obj, "prompt_token_ids");
	if (name < 0 || !SparkJsonTokenIsType(doc, toks, SPARK_JSON_TOKEN_ARRAY) || !prompt_copy_name(doc, name, p->name))
		return SPARK_STATUS_PARSE_ERROR;
	p->count = SparkJsonGetArrayElementCount(doc, toks);
	p->tokens = p->count ? prompt_map(p->count * sizeof(uint32_t)) : 0;
	if (!p->tokens)
		return SPARK_STATUS_PARSE_ERROR;
	int32_t el = SparkJsonGetArrayElementFirst(doc, toks);
	for (uint32_t i = 0; i < p->count; i++) {
		if (el < 0 || SparkJsonGetUInt32(doc, el, &p->tokens[i]))
			return SPARK_STATUS_PARSE_ERROR;
		el = SparkJsonGetArrayElementNext(doc, toks, el);
	}
	return SPARK_STATUS_OK;
}

SparkStatus SparkTokenPromptsLoad(const char *path, SparkTokenPrompts *prompts)
{
	SparkJsonDocument doc;
	memset(prompts, 0, sizeof(*prompts));
	SparkJsonDocumentReset(&doc);
	SparkStatus st = SparkJsonLoadFile(path, &doc);
	if (st)
		return st;
	int32_t root = SparkJsonGetRootToken(&doc);
	int32_t list = root >= 0 ? SparkJsonFindObjectMember(&doc, root, "prompts") : -1;
	prompts->count = SparkJsonTokenIsType(&doc, list, SPARK_JSON_TOKEN_ARRAY)
		? SparkJsonGetArrayElementCount(&doc, list) : 0;
	prompts->prompts = prompts->count ? prompt_map(prompts->count * sizeof(SparkTokenPrompt)) : 0;
	st = prompts->prompts ? SPARK_STATUS_OK : SPARK_STATUS_PARSE_ERROR;
	int32_t el = SparkJsonGetArrayElementFirst(&doc, list);
	for (uint32_t i = 0; !st && i < prompts->count; i++) {
		st = prompt_load_one(&doc, el, &prompts->prompts[i]);
		el = SparkJsonGetArrayElementNext(&doc, list, el);
	}
	SparkJsonDocumentDestroy(&doc);
	if (st) {
		fprintf(stderr, "token_prompts: %s is not a {\"prompts\": [{\"name\", \"prompt_token_ids\"}]} file\n", path);
		SparkTokenPromptsFree(prompts);
	}
	return st;
}

void SparkTokenPromptsFree(SparkTokenPrompts *prompts)
{
	for (uint32_t i = 0; prompts->prompts && i < prompts->count; i++)
		if (prompts->prompts[i].tokens)
			munmap(prompts->prompts[i].tokens, prompts->prompts[i].count * sizeof(uint32_t));
	if (prompts->prompts)
		munmap(prompts->prompts, prompts->count * sizeof(SparkTokenPrompt));
	memset(prompts, 0, sizeof(*prompts));
}
