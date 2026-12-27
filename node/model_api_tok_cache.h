#ifndef MODEL_API_TOK_CACHE_H
#define MODEL_API_TOK_CACHE_H

#include "model_api_http_helpers.h"

typedef struct ApiTokCacheSlot {
	uint64_t hash;
	uint64_t tick;
	char *text;
	uint32_t *tokens;
	uint32_t bytes;
	uint32_t count;
	uint32_t chat;
	uint32_t suffix_off;
	uint32_t cache_pt;
	uint32_t min_adv;
} ApiTokCacheSlot;

static pthread_mutex_t ApiWorkspacePoolMutex = PTHREAD_MUTEX_INITIALIZER;
static SparkTokenizerWorkspace ApiWorkspacePool[API_WORKSPACE_POOL_SIZE];
static uint32_t ApiWorkspacePoolCount;
static ApiTokCacheSlot ApiTokCache[8];
static uint64_t ApiTokCacheTick;

typedef struct ApiPromptInput {
	int32_t fd;
	char *text;
	uint32_t bytes;
	uint32_t chat;
	uint32_t tpl_heap;
	uint32_t suffix_off;
	uint32_t *prompt;
	uint32_t prompt_len;
} ApiPromptInput;

static int32_t api_workspace_acquire(SparkTokenizerWorkspace *workspace, uint32_t min_symbols)
{
	int32_t pooled = 0;
	SparkTokenizerWorkspaceReset(workspace);
	pthread_mutex_lock(&ApiWorkspacePoolMutex);
	if (ApiWorkspacePoolCount > 0u) {
		*workspace = ApiWorkspacePool[--ApiWorkspacePoolCount];
		pooled = 1;
	}
	pthread_mutex_unlock(&ApiWorkspacePoolMutex);
	if (pooled != 0)
		return 1;
	return SparkTokenizerWorkspaceInitialize(workspace, min_symbols) == SPARK_STATUS_OK;
}

static void api_workspace_release(SparkTokenizerWorkspace *workspace)
{
	if (workspace->maximum_symbol_count <= API_WORKSPACE_POOL_MAX_SYMBOLS) {
		pthread_mutex_lock(&ApiWorkspacePoolMutex);
		if (ApiWorkspacePoolCount < API_WORKSPACE_POOL_SIZE) {
			ApiWorkspacePool[ApiWorkspacePoolCount++] = *workspace;
			pthread_mutex_unlock(&ApiWorkspacePoolMutex);
			SparkTokenizerWorkspaceReset(workspace);
			return;
		}
		pthread_mutex_unlock(&ApiWorkspacePoolMutex);
	}
	SparkTokenizerWorkspaceDestroy(workspace);
}

static int32_t api_chat_cache_ready(
	const SparkModelServingAdapterDescriptor *ad, uint32_t sfx_b)
{
	if (ad == 0 || ad->cache_checkpoint_token_count == 0u || ad->cache_block_token_count == 0u)
		return 0;
	return (sfx_b != 0u && sfx_b <= 256u) ? 1 : 0;
}

static void api_apply_chat_body_pt(
	uint32_t block, uint32_t pt_cand, uint32_t pfx_n, uint32_t limit_n, ApiOptions *opt)
{
	if (pt_cand < block || pt_cand + pfx_n >= limit_n)
		return;
	opt->cache_points[0] = pt_cand + pfx_n;
	opt->cache_point_count = 1u;
	if (S.prefix_checkpoint_interval == 0u)
		opt->cache_point_min_advance = 4u * block;
}

static void api_set_chat_cache_pt(
	const ApiPromptInput *in, uint32_t pfx_n, SparkTokenizerWorkspace *ws,
	const SparkTokenizerEncoding *enc, ApiOptions *opt)
{
	const SparkModelServingAdapterDescriptor *ad = api_adapter_desc();
	uint32_t sfx_b = in->bytes - in->suffix_off;
	uint32_t sfx_ids[256];
	SparkTokenizerEncoding sfx_enc;
	uint32_t body_end;
	uint32_t margin;
	uint32_t gran;
	if (!api_chat_cache_ready(ad, sfx_b))
		return;
	SparkTokenizerEncodingReset(&sfx_enc);
	sfx_enc.token_capacity = 256u;
	sfx_enc.token_ids = sfx_ids;
	if (SparkTokenizerSidecarEncodeText(&Sidecar, in->text + in->suffix_off,
		sfx_b, 0u, ws, &sfx_enc) != SPARK_STATUS_OK)
		return;
	if (sfx_enc.token_count == 0u || enc->token_count <= sfx_enc.token_count + 2u)
		return;
	body_end = enc->token_count - sfx_enc.token_count;
	margin = memcmp(enc->token_ids + body_end, sfx_ids,
		(size_t)sfx_enc.token_count * sizeof(uint32_t)) == 0 ? 1u : 2u;
	if (body_end < 4u * ad->cache_block_token_count || body_end <= margin)
		return;
	gran = ad->cache_block_token_count >= 32u ? 32u : 1u;
	api_apply_chat_body_pt(ad->cache_block_token_count, ((body_end - margin) / gran) * gran,
		pfx_n, enc->token_count + pfx_n - 1u, opt);
}

static void api_insert_cache_point(ApiOptions *options, uint32_t point)
{
	uint32_t index;
	uint32_t shift;
	if (point == 0u || options->cache_point_count >= SPARK_MODEL_BATCH_ENGINE_MAX_CACHE_POINTS)
		return;
	for (index = 0u; index < options->cache_point_count; index++) {
		if (options->cache_points[index] == point)
			return;
		if (options->cache_points[index] > point)
			break;
	}
	for (shift = options->cache_point_count; shift > index; shift--)
		options->cache_points[shift] = options->cache_points[shift - 1u];
	options->cache_points[index] = point;
	options->cache_point_count++;
}

static int32_t api_can_add_periodic_pts(
	uint32_t prompt_len, const ApiOptions *opt, const SparkModelServingAdapterDescriptor *ad)
{
	if (S.prefix_checkpoint_interval == 0u || opt->explicit_cache_points != 0u)
		return 0;
	if (opt->cache_point_count >= SPARK_MODEL_BATCH_ENGINE_MAX_CACHE_POINTS || prompt_len < 2u)
		return 0;
	if (ad == 0 || ad->cache_checkpoint_token_count == 0u || ad->cache_block_token_count == 0u)
		return 0;
	return 1;
}

static void api_maybe_add_periodic_pts(uint32_t prompt_len, ApiOptions *options)
{
	const SparkModelServingAdapterDescriptor *ad = api_adapter_desc();
	uint32_t block;
	uint32_t interval;
	uint32_t limit;
	uint32_t point;
	if (!api_can_add_periodic_pts(prompt_len, options, ad))
		return;
	block = ad->cache_block_token_count;
	interval = (S.prefix_checkpoint_interval / block) * block;
	if (interval == 0u)
		interval = block;
	limit = prompt_len - 1u;
	point = (limit / interval) * interval;
	if (point == limit && point >= interval)
		point -= interval;
	while (point > 0u && options->cache_point_count < SPARK_MODEL_BATCH_ENGINE_MAX_CACHE_POINTS) {
		if (point % ad->cache_checkpoint_token_count != 0u)
			api_insert_cache_point(options, point);
		if (point <= interval)
			break;
		point -= interval;
	}
}

static uint64_t api_fnv1a64(const char *s, uint32_t n)
{
	uint64_t h = UINT64_C(14695981039346656037);
	uint32_t i;
	for (i = 0u; i < n; ++i) {
		h ^= (uint8_t)s[i];
		h *= UINT64_C(1099511628211);
	}
	return h;
}

static void api_tok_slot_store_alloc(
	const ApiPromptInput *in, const uint32_t *toks, uint32_t count, const ApiOptions *opt)
{
	char *tc;
	uint32_t *kc;
	uint64_t h;
	uint32_t vic = 0u;
	uint32_t i;
	if (in->bytes < 1024u || in->bytes > (1u << 20) || count == 0u)
		return;
	tc = (char *)api_arena_alloc(in->bytes);
	kc = (uint32_t *)api_arena_alloc((size_t)count * sizeof(uint32_t));
	if (tc == 0 || kc == 0) {
		api_arena_release(tc);
		api_arena_release(kc);
		return;
	}
	memcpy(tc, in->text, in->bytes);
	memcpy(kc, toks, (size_t)count * sizeof(uint32_t));
	h = api_fnv1a64(in->text, in->bytes);
	pthread_mutex_lock(&ApiWorkspacePoolMutex);
	for (i = 0u; i < 8u; ++i) {
		if (ApiTokCache[i].text == 0 ||
			(ApiTokCache[i].hash == h && ApiTokCache[i].bytes == in->bytes)) {
			vic = i;
			break;
		}
		if (ApiTokCache[i].tick < ApiTokCache[vic].tick)
			vic = i;
	}
	api_arena_release(ApiTokCache[vic].text);
	api_arena_release(ApiTokCache[vic].tokens);
	ApiTokCache[vic] = (ApiTokCacheSlot){
		h, ++ApiTokCacheTick, tc, kc, in->bytes, count, in->chat, in->suffix_off,
		opt->cache_point_count == 1u ? opt->cache_points[0] : 0u, opt->cache_point_min_advance,
	};
	pthread_mutex_unlock(&ApiWorkspacePoolMutex);
}

static int32_t api_tok_exact_hit_alloc(
	ApiTokCacheSlot *e, uint64_t h, uint32_t pfx_n, ApiPromptInput *in, ApiOptions *opt)
{
	uint32_t *dst;
	if (e->text == 0 || e->hash != h || e->bytes != in->bytes)
		return 0;
	if (e->chat != in->chat || e->suffix_off != in->suffix_off)
		return 0;
	if (memcmp(e->text, in->text, in->bytes) != 0)
		return 0;
	dst = (uint32_t *)api_arena_alloc(((size_t)e->count + pfx_n) * sizeof(uint32_t));
	if (dst == 0)
		return 0;
	e->tick = ++ApiTokCacheTick;
	memcpy(dst, TextPromptPrefix, (size_t)pfx_n * sizeof(uint32_t));
	memcpy(dst + pfx_n, e->tokens, (size_t)e->count * sizeof(uint32_t));
	if (in->chat != 0u && opt->cache_point_count == 0u && e->cache_pt != 0u) {
		opt->cache_points[0] = e->cache_pt;
		opt->cache_point_count = 1u;
		opt->cache_point_min_advance = e->min_adv;
	}
	in->prompt = dst;
	in->prompt_len = e->count + pfx_n;
	return 1;
}

typedef struct ApiTokPrefixBase {
	uint32_t *toks;
	uint32_t cnt;
	uint32_t bytes;
} ApiTokPrefixBase;

static void api_tok_prefix_cand_alloc(
	ApiTokCacheSlot *e, const ApiPromptInput *in, ApiTokPrefixBase *base)
{
	if (e->text == 0 || e->bytes < 2048u || e->count < 64u)
		return;
	if (in->bytes <= e->bytes || in->bytes - e->bytes > 16384u || e->bytes <= base->bytes)
		return;
	if (memcmp(e->text, in->text, e->bytes) != 0)
		return;
	api_arena_release(base->toks);
	base->toks = (uint32_t *)api_arena_alloc((size_t)e->count * sizeof(uint32_t));
	if (base->toks != 0) {
		memcpy(base->toks, e->tokens, (size_t)e->count * sizeof(uint32_t));
		base->cnt = e->count;
		base->bytes = e->bytes;
		e->tick = ++ApiTokCacheTick;
	}
}

static uint32_t api_tok_find_splice_back(const char *text, uint32_t base_bytes)
{
	uint32_t back = base_bytes > 768u ? base_bytes - 512u : 256u;
	while (back > 128u && ((uint8_t)text[back] & 0xc0u) == 0x80u)
		back--;
	while (back > 128u && base_bytes - back < 640u && text[back] != '\n' && text[back] != ' ')
		back--;
	return back;
}

static uint32_t api_tok_unique_overlap(
	const uint32_t *base_toks, uint32_t base_cnt, const uint32_t *tail_ids, uint32_t tail_cnt)
{
	uint32_t k_max = base_cnt < tail_cnt ? base_cnt : tail_cnt;
	uint32_t k_hit = 0u;
	uint32_t matches = 0u;
	uint32_t k;
	if (k_max > 256u)
		k_max = 256u;
	for (k = 16u; k <= k_max; ++k) {
		if (memcmp(base_toks + (base_cnt - k), tail_ids, (size_t)k * sizeof(uint32_t)) == 0) {
			k_hit = k;
			matches++;
		}
	}
	return matches == 1u ? k_hit : 0u;
}

static int32_t api_tok_splice_tail_alloc(
	ApiPromptInput *in, uint32_t pfx_n, ApiOptions *opt, ApiTokPrefixBase *base)
{
	uint32_t back = api_tok_find_splice_back(in->text, base->bytes);
	uint32_t tail_b = in->bytes - back;
	SparkTokenizerWorkspace ws;
	SparkTokenizerEncoding tenc;
	uint32_t *tail_ids = (uint32_t *)api_arena_alloc(((size_t)tail_b + 1u) * sizeof(uint32_t));
	uint32_t k_hit = 0u;
	uint32_t *dst = 0;
	if (tail_ids == 0 || !api_workspace_acquire(&ws, tail_b + 1u)) {
		api_arena_release(base->toks);
		api_arena_release(tail_ids);
		return 0;
	}
	SparkTokenizerEncodingReset(&tenc);
	tenc.token_capacity = tail_b + 1u;
	tenc.token_ids = tail_ids;
	if (SparkTokenizerSidecarEncodeText(&Sidecar, in->text + back, tail_b, 0u, &ws, &tenc) ==
		SPARK_STATUS_OK)
		k_hit = api_tok_unique_overlap(base->toks, base->cnt, tail_ids, tenc.token_count);
	if (k_hit != 0u)
		dst = (uint32_t *)api_arena_alloc(
			((size_t)(base->cnt - k_hit) + tenc.token_count + pfx_n) * sizeof(uint32_t));
	if (dst != 0) {
		uint32_t tot = base->cnt - k_hit + tenc.token_count;
		SparkTokenizerEncoding fenc = {
			.token_ids = dst + pfx_n, .token_count = tot, .token_capacity = tot,
		};
		memcpy(dst, TextPromptPrefix, (size_t)pfx_n * sizeof(uint32_t));
		memcpy(dst + pfx_n, base->toks, (size_t)(base->cnt - k_hit) * sizeof(uint32_t));
		memcpy(dst + pfx_n + base->cnt - k_hit, tail_ids,
			(size_t)tenc.token_count * sizeof(uint32_t));
		if (in->chat != 0u && opt->cache_point_count == 0u && in->suffix_off < in->bytes)
			api_set_chat_cache_pt(in, pfx_n, &ws, &fenc, opt);
		api_workspace_release(&ws);
		api_arena_release(base->toks);
		api_arena_release(tail_ids);
		api_tok_slot_store_alloc(in, dst + pfx_n, tot, opt);
		in->prompt = dst;
		in->prompt_len = tot + pfx_n;
		return 1;
	}
	api_workspace_release(&ws);
	api_arena_release(base->toks);
	api_arena_release(tail_ids);
	return 0;
}

static int32_t api_tok_cache_alloc(ApiPromptInput *in, uint32_t pfx_n, ApiOptions *opt)
{
	uint64_t h;
	ApiTokPrefixBase base = {0, 0u, 0u};
	uint32_t i;
	if (in->bytes < 1024u || in->bytes > (1u << 20))
		return 0;
	h = api_fnv1a64(in->text, in->bytes);
	pthread_mutex_lock(&ApiWorkspacePoolMutex);
	for (i = 0u; i < 8u; ++i) {
		if (api_tok_exact_hit_alloc(&ApiTokCache[i], h, pfx_n, in, opt)) {
			pthread_mutex_unlock(&ApiWorkspacePoolMutex);
			api_arena_release(base.toks);
			return 1;
		}
		api_tok_prefix_cand_alloc(&ApiTokCache[i], in, &base);
	}
	pthread_mutex_unlock(&ApiWorkspacePoolMutex);
	if (base.toks == 0)
		return 0;
	return api_tok_splice_tail_alloc(in, pfx_n, opt, &base);
}

static void api_chat_tpl_release(char *ptr)
{
	(free)(ptr);
}

static void api_prompt_text_free(ApiPromptInput *in)
{
	if (in->tpl_heap != 0u)
		api_chat_tpl_release(in->text);
	else
		api_arena_release(in->text);
	in->text = 0;
	in->tpl_heap = 0u;
}

static int32_t api_encode_prompt_alloc(ApiPromptInput *in, ApiOptions *options)
{
	SparkTokenizerWorkspace ws;
	SparkTokenizerEncoding enc;
	SparkStatus st;
	uint32_t pfx_n = in->chat == 0u ? TextPromptPrefixCount : 0u;
	uint32_t *prompt;
	if (in->bytes == 0u) {
		api_prompt_text_free(in);
		send_response(in->fd, 400,
			"{\"error\":{\"message\":\"prompt is empty\","
			"\"type\":\"invalid_request_error\",\"code\":\"invalid_prompt\"}}");
		return 0;
	}
	if (api_tok_cache_alloc(in, pfx_n, options)) {
		api_prompt_text_free(in);
		return 1;
	}
	prompt = (uint32_t *)api_arena_alloc(((size_t)in->bytes + 1u + pfx_n) * sizeof(uint32_t));
	if (prompt == 0 || !api_workspace_acquire(&ws, in->bytes + 1u)) {
		api_prompt_text_free(in);
		api_arena_release(prompt);
		send_response(in->fd, 500, "{\"error\":\"oom\"}");
		return 0;
	}
	SparkTokenizerEncodingReset(&enc);
	enc.token_capacity = in->bytes + 1u;
	enc.token_ids = prompt + pfx_n;
	st = SparkTokenizerSidecarEncodeText(&Sidecar, in->text, in->bytes, 0u, &ws, &enc);
	if (st == SPARK_STATUS_OK && in->chat != 0u &&
		options->cache_point_count == 0u && in->suffix_off < in->bytes)
		api_set_chat_cache_pt(in, pfx_n, &ws, &enc, options);
	api_workspace_release(&ws);
	if (st == SPARK_STATUS_OK)
		api_tok_slot_store_alloc(in, prompt + pfx_n, enc.token_count, options);
	api_prompt_text_free(in);
	if (st != SPARK_STATUS_OK) {
		char err[160];
		api_arena_release(prompt);
		(void)snprintf(err, sizeof(err),
			"{\"error\":{\"message\":\"tokenizer sidecar failed to encode the prompt "
			"(status %u)\",\"type\":\"invalid_request_error\",\"code\":\"encode_failed\"}}",
			(uint32_t)st);
		send_response(in->fd, 400, err);
		return 0;
	}
	memcpy(prompt, TextPromptPrefix, (size_t)pfx_n * sizeof(uint32_t));
	in->prompt = prompt;
	in->prompt_len = enc.token_count + pfx_n;
	return 1;
}

#endif
