#include <stdio.h>
#include <string.h>

#include "sparkpipe/spark_json.h"
#include "tools/token_prompts.h"

enum {
	PROMPT_ARENA_SLOTS = 4u,
	PROMPT_SLOT_MAX_ITEMS = 1024u,
	PROMPT_SLOT_MAX_TOKENS = 524288u
};

typedef struct PromptArenaSlot {
	uint32_t in_use;
	uint32_t tok_used;
	SparkTokenPrompt items[PROMPT_SLOT_MAX_ITEMS];
	uint32_t tok_pool[PROMPT_SLOT_MAX_TOKENS];
} PromptArenaSlot;

static PromptArenaSlot g_prompt_arenas[PROMPT_ARENA_SLOTS];

static PromptArenaSlot *prompt_slot_acquire(void)
{
	for (uint32_t i = 0u; i < PROMPT_ARENA_SLOTS; i++) {
		if (!g_prompt_arenas[i].in_use) {
			g_prompt_arenas[i].in_use = 1u;
			g_prompt_arenas[i].tok_used = 0u;
			return &g_prompt_arenas[i];
		}
	}
	return 0;
}

static SparkStatus prompt_load_one(
	const SparkJsonDocument *doc,
	int32_t object,
	PromptArenaSlot *slot,
	SparkTokenPrompt *prompt)
{
	const int32_t name = SparkJsonFindObjectMember(doc, object, "name");
	const int32_t tokens = SparkJsonFindObjectMember(doc, object, "prompt_token_ids");
	uint32_t name_bytes = 0u;
	int32_t elem;
	if (name < 0 || tokens < 0 || !SparkJsonTokenIsType(doc, tokens, SPARK_JSON_TOKEN_ARRAY)) {
		return SPARK_STATUS_PARSE_ERROR;
	}
	if (SparkJsonDecodeToBuffer(doc, name, prompt->name, SPARK_TOKEN_PROMPT_NAME_BYTES, &name_bytes) !=
			SPARK_STATUS_OK || strlen(prompt->name) != name_bytes) {
		return SPARK_STATUS_PARSE_ERROR;
	}
	prompt->count = SparkJsonGetArrayElementCount(doc, tokens);
	if (!prompt->count || prompt->count > PROMPT_SLOT_MAX_TOKENS - slot->tok_used) {
		return SPARK_STATUS_PARSE_ERROR;
	}
	prompt->tokens = &slot->tok_pool[slot->tok_used];
	slot->tok_used += prompt->count;
	elem = SparkJsonGetArrayElementFirst(doc, tokens);
	for (uint32_t i = 0u; i < prompt->count; i++) {
		if (elem < 0 || SparkJsonGetUInt32(doc, elem, &prompt->tokens[i]) != SPARK_STATUS_OK) {
			return SPARK_STATUS_PARSE_ERROR;
		}
		elem = SparkJsonGetArrayElementNext(doc, tokens, elem);
	}
	return SPARK_STATUS_OK;
}

static SparkStatus prompt_load_list(
	const SparkJsonDocument *doc,
	int32_t list,
	SparkTokenPrompts *prompts)
{
	PromptArenaSlot *slot;
	int32_t elem;
	uint32_t count = SparkJsonGetArrayElementCount(doc, list);
	if (!count || count > PROMPT_SLOT_MAX_ITEMS) {
		return SPARK_STATUS_PARSE_ERROR;
	}
	slot = prompt_slot_acquire();
	if (!slot) {
		return SPARK_STATUS_CAPACITY_EXCEEDED;
	}
	memset(slot->items, 0, (size_t)count * sizeof(SparkTokenPrompt));
	prompts->prompts = slot->items;
	prompts->count = count;
	elem = SparkJsonGetArrayElementFirst(doc, list);
	for (uint32_t i = 0u; i < count; i++) {
		SparkStatus st = prompt_load_one(doc, elem, slot, &prompts->prompts[i]);
		if (st != SPARK_STATUS_OK) {
			return st;
		}
		elem = SparkJsonGetArrayElementNext(doc, list, elem);
	}
	return SPARK_STATUS_OK;
}

SparkStatus SparkTokenPromptsLoad(const char *path, SparkTokenPrompts *prompts)
{
	SparkJsonDocument doc;
	int32_t root;
	int32_t list;
	SparkStatus status;
	memset(prompts, 0, sizeof(*prompts));
	SparkJsonDocumentReset(&doc);
	status = SparkJsonLoadFile(path, &doc);
	if (status != SPARK_STATUS_OK) {
		return status;
	}
	root = SparkJsonGetRootToken(&doc);
	list = root >= 0 ? SparkJsonFindObjectMember(&doc, root, "prompts") : -1;
	if (list < 0 || !SparkJsonTokenIsType(&doc, list, SPARK_JSON_TOKEN_ARRAY)) {
		status = SPARK_STATUS_PARSE_ERROR;
	} else {
		status = prompt_load_list(&doc, list, prompts);
	}
	SparkJsonDocumentDestroy(&doc);
	if (status != SPARK_STATUS_OK) {
		fprintf(stderr, "token_prompts: %s is not a {\"prompts\": [{\"name\", \"prompt_token_ids\"}]} file\n", path);
		SparkTokenPromptsFree(prompts);
	}
	return status;
}

void SparkTokenPromptsFree(SparkTokenPrompts *prompts)
{
	if (!prompts) {
		return;
	}
	for (uint32_t i = 0u; i < PROMPT_ARENA_SLOTS; i++) {
		if (prompts->prompts == g_prompt_arenas[i].items) {
			g_prompt_arenas[i].in_use = 0u;
			g_prompt_arenas[i].tok_used = 0u;
		}
	}
	memset(prompts, 0, sizeof(*prompts));
}
