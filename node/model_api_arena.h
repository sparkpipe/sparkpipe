#ifndef MODEL_API_ARENA_H
#define MODEL_API_ARENA_H

#include <sys/mman.h>
#include "node_json_view.h"
#include "model_api_types.h"

#ifndef MAP_ANONYMOUS
#define MAP_ANONYMOUS MAP_ANON
#endif
#ifndef MAP_NORESERVE
#define MAP_NORESERVE 0
#endif

#define API_ARENA_PAGE_SHIFT 12u
#define API_ARENA_PAGE_BYTES 4096u
#define API_ARENA_MAX_PAGES 131072u

typedef struct ApiExtentArena {
	pthread_mutex_t lock;
	uint8_t *base;
	size_t total_bytes;
	uint32_t total_pages;
	uint32_t hint;
	uint8_t used[API_ARENA_MAX_PAGES];
	uint32_t run_len[API_ARENA_MAX_PAGES];
} ApiExtentArena;

static ApiExtentArena ApiArena = {
	.lock = PTHREAD_MUTEX_INITIALIZER,
};
static pthread_once_t ApiArenaOnce = PTHREAD_ONCE_INIT;

static void api_arena_setup_mmap(void)
{
	uint32_t pages = API_ARENA_MAX_PAGES;
	int32_t flags = MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE;
	while (pages >= 4096u) {
		size_t bytes = (size_t)pages * API_ARENA_PAGE_BYTES;
		void *mem = mmap(0, bytes, PROT_READ | PROT_WRITE, flags, -1, 0);
		if (mem != MAP_FAILED) {
			ApiArena.base = (uint8_t *)mem;
			ApiArena.total_bytes = bytes;
			ApiArena.total_pages = pages;
			ApiArena.hint = 0u;
			return;
		}
		pages /= 2u;
	}
}

static inline void api_arena_init_pool(void)
{
	(void)pthread_once(&ApiArenaOnce, api_arena_setup_mmap);
}

static inline int32_t api_arena_owns(const void *ptr)
{
	uintptr_t addr = (uintptr_t)ptr;
	uintptr_t base = (uintptr_t)ApiArena.base;
	if (ptr == 0 || ApiArena.base == 0 || addr < base)
		return 0;
	return (addr - base) < ApiArena.total_bytes ? 1 : 0;
}

static uint32_t api_arena_find_run(uint32_t start, uint32_t limit, uint32_t need)
{
	uint32_t idx = start;
	while (idx + need <= limit) {
		uint32_t step = 0u;
		while (step < need && ApiArena.used[idx + step] == 0u)
			step++;
		if (step == need)
			return idx;
		idx += step + 1u;
	}
	return UINT32_MAX;
}

static void *api_arena_alloc_raw(size_t bytes, uint32_t zero_fill)
{
	uint32_t need;
	uint32_t page;
	void *out = 0;
	api_arena_init_pool();
	if (ApiArena.base == 0 || bytes > ApiArena.total_bytes)
		return 0;
	need = (uint32_t)((bytes + API_ARENA_PAGE_BYTES - 1u) >> API_ARENA_PAGE_SHIFT);
	if (need == 0u)
		need = 1u;
	pthread_mutex_lock(&ApiArena.lock);
	page = api_arena_find_run(ApiArena.hint, ApiArena.total_pages, need);
	if (page == UINT32_MAX && ApiArena.hint > 0u)
		page = api_arena_find_run(0u, ApiArena.total_pages, need);
	if (page != UINT32_MAX) {
		memset(ApiArena.used + page, 1, need);
		ApiArena.run_len[page] = need;
		ApiArena.hint = page + need < ApiArena.total_pages ? page + need : 0u;
		out = ApiArena.base + ((size_t)page << API_ARENA_PAGE_SHIFT);
	}
	pthread_mutex_unlock(&ApiArena.lock);
	if (out != 0 && zero_fill != 0u && bytes != 0u)
		memset(out, 0, bytes);
	return out;
}

static inline void *api_arena_alloc(size_t bytes)
{
	return api_arena_alloc_raw(bytes, 0u);
}

static inline void *api_arena_calloc(size_t count, size_t elem_bytes)
{
	if (elem_bytes != 0u && count > SIZE_MAX / elem_bytes)
		return 0;
	return api_arena_alloc_raw(count * elem_bytes, 1u);
}

static void api_arena_release_unlocked(uint32_t page)
{
	uint32_t count = ApiArena.run_len[page];
	if (count == 0u || page + count > ApiArena.total_pages)
		return;
	ApiArena.run_len[page] = 0u;
	memset(ApiArena.used + page, 0, count);
	if (page < ApiArena.hint)
		ApiArena.hint = page;
}

static void api_arena_release(void *ptr)
{
	uintptr_t off;
	uint32_t page;
	if (!api_arena_owns(ptr))
		return;
	off = (uintptr_t)ptr - (uintptr_t)ApiArena.base;
	if ((off & (API_ARENA_PAGE_BYTES - 1u)) != 0u)
		return;
	page = (uint32_t)(off >> API_ARENA_PAGE_SHIFT);
	pthread_mutex_lock(&ApiArena.lock);
	api_arena_release_unlocked(page);
	pthread_mutex_unlock(&ApiArena.lock);
}

static int32_t api_arena_try_extend(uint32_t page, uint32_t cur, uint32_t need)
{
	uint32_t extra = need - cur;
	uint32_t k;
	if (page + need > ApiArena.total_pages)
		return 0;
	for (k = 0u; k < extra; k++) {
		if (ApiArena.used[page + cur + k] != 0u)
			return 0;
	}
	memset(ApiArena.used + page + cur, 1, extra);
	ApiArena.run_len[page] = need;
	return 1;
}

static void *api_arena_grow(void *ptr, size_t old_bytes, size_t new_bytes)
{
	uintptr_t off;
	uint32_t page;
	uint32_t cur;
	uint32_t need;
	void *fresh;
	if (ptr == 0)
		return api_arena_alloc(new_bytes);
	if (!api_arena_owns(ptr))
		return 0;
	off = (uintptr_t)ptr - (uintptr_t)ApiArena.base;
	page = (uint32_t)(off >> API_ARENA_PAGE_SHIFT);
	need = (uint32_t)((new_bytes + API_ARENA_PAGE_BYTES - 1u) >> API_ARENA_PAGE_SHIFT);
	if (need == 0u)
		need = 1u;
	pthread_mutex_lock(&ApiArena.lock);
	cur = ApiArena.run_len[page];
	if (cur >= need || (cur != 0u && api_arena_try_extend(page, cur, need))) {
		pthread_mutex_unlock(&ApiArena.lock);
		return ptr;
	}
	pthread_mutex_unlock(&ApiArena.lock);
	fresh = api_arena_alloc(new_bytes);
	if (fresh == 0)
		return 0;
	if (old_bytes != 0u)
		memcpy(fresh, ptr, old_bytes < new_bytes ? old_bytes : new_bytes);
	api_arena_release(ptr);
	return fresh;
}

static SparkStatus api_json_parse_arena(
	const char *body, size_t bytes, SparkJsonDocument *doc, void **scratch_out)
{
	uint32_t tok_cap;
	size_t text_aln = (bytes + 8u) & ~(size_t)7u;
	size_t total;
	uint8_t *mem;
	char *text_copy;
	SparkJsonToken *toks;
	SparkStatus st;
	*scratch_out = 0;
	SparkJsonDocumentReset(doc);
	if (body == 0 || bytes > (size_t)INT32_MAX)
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	tok_cap = bytes / 2u + 16u;
	if (tok_cap < 256u)
		tok_cap = 256u;
	total = text_aln + (size_t)tok_cap * sizeof(SparkJsonToken);
	mem = (uint8_t *)api_arena_alloc(total);
	if (mem == 0)
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	text_copy = (char *)mem;
	memcpy(text_copy, body, bytes);
	text_copy[bytes] = '\0';
	toks = (SparkJsonToken *)(void *)(mem + text_aln);
	st = node_json_parse_inplace(text_copy, bytes, toks, tok_cap, doc);
	if (st != SPARK_STATUS_OK) {
		api_arena_release(mem);
		return st;
	}
	*scratch_out = mem;
	return SPARK_STATUS_OK;
}

static inline SparkStatus api_json_copy_bytes_arena(
	const SparkJsonDocument *doc, int32_t tok, char **out, uint32_t *out_len)
{
	size_t cap;
	char *buf;
	SparkStatus st;
	*out = 0;
	if (!SparkJsonTokenIsType(doc, tok, SPARK_JSON_TOKEN_STRING))
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	cap = (size_t)(doc->tokens[tok].end - doc->tokens[tok].start) + 1u;
	buf = (char *)api_arena_alloc(cap);
	if (buf == 0)
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	st = node_json_decode_bytes(doc, tok, buf, cap, out_len);
	if (st != SPARK_STATUS_OK) {
		api_arena_release(buf);
		return st;
	}
	*out = buf;
	return SPARK_STATUS_OK;
}

static inline SparkStatus api_json_copy_raw_arena(
	const SparkJsonDocument *doc, int32_t tok, char **out, uint32_t *out_len)
{
	size_t raw_len;
	char *buf;
	*out = 0;
	if (doc == 0 || tok < 0 || (uint32_t)tok >= doc->token_count)
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	raw_len = (size_t)(doc->tokens[tok].end - doc->tokens[tok].start);
	buf = (char *)api_arena_alloc(raw_len + 1u);
	if (buf == 0)
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if (raw_len != 0u)
		memcpy(buf, doc->text + doc->tokens[tok].start, raw_len);
	buf[raw_len] = '\0';
	*out = buf;
	if (out_len != 0)
		*out_len = (uint32_t)raw_len;
	return SPARK_STATUS_OK;
}

#ifndef MODEL_API_MAIN_TU
static inline void api_arena_compat_release(void *ptr)
{
	if (ptr == 0)
		return;
	if (api_arena_owns(ptr)) {
		api_arena_release(ptr);
		return;
	}
	(free)(ptr);
}
#define free(p) api_arena_compat_release(p)
#endif

#endif
