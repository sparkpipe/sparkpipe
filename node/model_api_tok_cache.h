#ifndef MODEL_API_TOK_CACHE_H
#define MODEL_API_TOK_CACHE_H

#include "model_api_http_helpers.h"

typedef struct ApiTokCacheSlot {
	uint64_t hash, tick;
	uint32_t state, bytes, count, chat, suffix_off, cache_pt, min_adv;
} ApiTokCacheSlot;

static SparkTokenizerWorkspace ApiWorkspacePool[API_WORKSPACE_POOL_SIZE];
static uint32_t ApiWsState[API_WORKSPACE_POOL_SIZE];
static ApiTokCacheSlot ApiTokCache[8];
static char ApiTokTextPool[8][1u << 20];
static uint32_t ApiTokIdsPool[8][(1u << 20) + 1u];
static uint32_t ApiTokBasePool[4][(1u << 20) + 1u];
static uint32_t ApiTokBaseBusy;
static uint64_t ApiTokCacheTick;
static char ApiPromptTextPool[8][API_MAX_BODY + 1u];
static uint32_t ApiPromptTextBusy;

typedef struct ApiPromptInput {
	int32_t fd;
	char *text;
	uint32_t bytes, chat, suffix_off;
	uint32_t *prompt;
	uint32_t prompt_len;
} ApiPromptInput;

static int32_t api_workspace_acquire(SparkTokenizerWorkspace *workspace, uint32_t min_symbols)
{
	uint32_t i;
	SparkTokenizerWorkspaceReset(workspace);
	for (i = 0u; i < API_WORKSPACE_POOL_SIZE; ++i) {
		uint32_t exp = 1u;
		if (__atomic_compare_exchange_n(&ApiWsState[i], &exp, 2u,
				0, __ATOMIC_ACQ_REL, __ATOMIC_RELAXED)) {
			*workspace = ApiWorkspacePool[i];
			__atomic_store_n(&ApiWsState[i], 0u, __ATOMIC_RELEASE);
			return 1;
		}
	}
	return SparkTokenizerWorkspaceInitialize(workspace, min_symbols) == SPARK_STATUS_OK;
}

static void api_workspace_release(SparkTokenizerWorkspace *workspace)
{
	uint32_t i;
	if (workspace->maximum_symbol_count <= API_WORKSPACE_POOL_MAX_SYMBOLS) {
		for (i = 0u; i < API_WORKSPACE_POOL_SIZE; ++i) {
			uint32_t exp = 0u;
			if (__atomic_compare_exchange_n(&ApiWsState[i], &exp, 2u,
					0, __ATOMIC_ACQ_REL, __ATOMIC_RELAXED)) {
				ApiWorkspacePool[i] = *workspace;
				__atomic_store_n(&ApiWsState[i], 1u, __ATOMIC_RELEASE);
				SparkTokenizerWorkspaceReset(workspace);
				return;
			}
		}
	}
	SparkTokenizerWorkspaceDestroy(workspace);
}

static int32_t api_chat_cache_ready(
	const SparkModelServingAdapterDescriptor *ad, uint32_t sfx_b)
{
	if (!ad || !ad->cache_checkpoint_token_count || !ad->cache_block_token_count)
		return 0;
	return (sfx_b && sfx_b <= 256u);
}

static void api_apply_chat_body_pt(
	uint32_t block, uint32_t pt_cand, uint32_t pfx_n, uint32_t limit_n, ApiOptions *opt)
{
	if (pt_cand < block || pt_cand + pfx_n >= limit_n)
		return;
	opt->cache_points[0] = pt_cand + pfx_n;
	opt->cache_point_count = 1u;
	if (!S.prefix_checkpoint_interval)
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
	uint32_t body_end, margin, gran;
	if (!api_chat_cache_ready(ad, sfx_b))
		return;
	SparkTokenizerEncodingReset(&sfx_enc);
	sfx_enc.token_capacity = 256u;
	sfx_enc.token_ids = sfx_ids;
	if (SparkTokenizerSidecarEncodeText(&Sidecar, in->text + in->suffix_off,
		sfx_b, 0u, ws, &sfx_enc) != SPARK_STATUS_OK)
		return;
	if (!sfx_enc.token_count || enc->token_count <= sfx_enc.token_count + 2u)
		return;
	body_end = enc->token_count - sfx_enc.token_count;
	margin = !memcmp(enc->token_ids + body_end, sfx_ids,
		(size_t)sfx_enc.token_count * sizeof(uint32_t)) ? 1u : 2u;
	if (body_end < 4u * ad->cache_block_token_count || body_end <= margin)
		return;
	gran = ad->cache_block_token_count >= 32u ? 32u : 1u;
	api_apply_chat_body_pt(ad->cache_block_token_count, ((body_end - margin) / gran) * gran,
		pfx_n, enc->token_count + pfx_n - 1u, opt);
}

static void api_push_periodic_pt(ApiOptions *opt, uint32_t pt)
{
	uint32_t n = opt->cache_point_count, i = n;
	while (i > 0u && opt->cache_points[i - 1u] > pt)
		i--;
	if (i > 0u && opt->cache_points[i - 1u] == pt)
		return;
	if (i < n)
		memmove(opt->cache_points + i + 1u, opt->cache_points + i,
			(size_t)(n - i) * sizeof(uint32_t));
	opt->cache_points[i] = pt;
	opt->cache_point_count = n + 1u;
}

static int32_t api_can_add_periodic_pts(
	uint32_t prompt_len, const ApiOptions *opt, const SparkModelServingAdapterDescriptor *ad)
{
	if (!S.prefix_checkpoint_interval || opt->explicit_cache_points )
		return 0;
	if (opt->cache_point_count >= SPARK_MODEL_BATCH_ENGINE_MAX_CACHE_POINTS || prompt_len < 2u)
		return 0;
	if (!ad || !ad->cache_checkpoint_token_count || !ad->cache_block_token_count)
		return 0;
	return 1;
}

static void api_maybe_add_periodic_pts(uint32_t prompt_len, ApiOptions *options)
{
	const SparkModelServingAdapterDescriptor *ad = api_adapter_desc();
	uint32_t block, interval, limit, point;
	if (!api_can_add_periodic_pts(prompt_len, options, ad))
		return;
	block = ad->cache_block_token_count;
	interval = (S.prefix_checkpoint_interval / block) * block;
	if (!interval)
		interval = block;
	limit = prompt_len - 1u;
	point = (limit / interval) * interval;
	if (point == limit && point >= interval)
		point -= interval;
	while (point > 0u && options->cache_point_count < SPARK_MODEL_BATCH_ENGINE_MAX_CACHE_POINTS) {
		if (point % ad->cache_checkpoint_token_count )
			api_push_periodic_pt(options, point);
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

static int32_t api_tok_pin_read(ApiTokCacheSlot *e)
{
	uint32_t st = __atomic_load_n(&e->state, __ATOMIC_ACQUIRE);
	while ((st & 1u) != 0u) {
		if (__atomic_compare_exchange_n(&e->state, &st, st + 2u,
				0, __ATOMIC_ACQ_REL, __ATOMIC_RELAXED))
			return 1;
	}
	return 0;
}

static void api_tok_unpin_read(ApiTokCacheSlot *e)
{
	__atomic_fetch_sub(&e->state, 2u, __ATOMIC_RELEASE);
}

static void api_tok_slot_store_alloc(
	const ApiPromptInput *in, const uint32_t *toks, uint32_t count, const ApiOptions *opt)
{
	uint64_t h, min_tick = UINT64_MAX;
	uint32_t vic = 8u, exp = 0u, i;
	if (in->bytes < 1024u || in->bytes > (1u << 20) || !count || count > (1u << 20))
		return;
	h = api_fnv1a64(in->text, in->bytes);
	for (i = 0u; i < 8u; ++i) {
		uint32_t st = __atomic_load_n(&ApiTokCache[i].state, __ATOMIC_ACQUIRE);
		uint64_t tk = __atomic_load_n(&ApiTokCache[i].tick, __ATOMIC_RELAXED);
		if (!st) {
			vic = i;
			exp = 0u;
			break;
		}
		if (st == 1u && ApiTokCache[i].hash == h &&
				ApiTokCache[i].bytes == in->bytes && ApiTokCache[i].chat == in->chat) {
			vic = i;
			exp = 1u;
			break;
		}
		if (st == 1u && tk < min_tick) {
			min_tick = tk;
			vic = i;
			exp = 1u;
		}
	}
	if (vic >= 8u || !__atomic_compare_exchange_n(&ApiTokCache[vic].state, &exp, 2u,
			0, __ATOMIC_ACQ_REL, __ATOMIC_RELAXED))
		return;
	memcpy(ApiTokTextPool[vic], in->text, in->bytes);
	memcpy(ApiTokIdsPool[vic], toks, (size_t)count * sizeof(uint32_t));
	ApiTokCache[vic].hash = h;
	ApiTokCache[vic].tick = __atomic_add_fetch(&ApiTokCacheTick, 1u, __ATOMIC_RELAXED);
	ApiTokCache[vic].bytes = in->bytes;
	ApiTokCache[vic].count = count;
	ApiTokCache[vic].chat = in->chat;
	ApiTokCache[vic].suffix_off = in->suffix_off;
	ApiTokCache[vic].cache_pt = opt->cache_point_count == 1u ? opt->cache_points[0] : 0u;
	ApiTokCache[vic].min_adv = opt->cache_point_min_advance;
	__atomic_store_n(&ApiTokCache[vic].state, 1u, __ATOMIC_RELEASE);
}

static int32_t api_tok_exact_hit_alloc(
	uint32_t idx, uint64_t h, uint32_t pfx_n, ApiPromptInput *in, ApiOptions *opt)
{
	ApiTokCacheSlot *e = &ApiTokCache[idx];
	uint32_t *dst;
	if (e->hash != h || e->bytes != in->bytes || e->chat != in->chat || e->suffix_off != in->suffix_off)
		return 0;
	if (memcmp(ApiTokTextPool[idx], in->text, in->bytes) != 0)
		return 0;
	dst = api_token_buf_alloc(e->count + pfx_n);
	if (!dst)
		return 0;
	__atomic_store_n(&e->tick, __atomic_add_fetch(&ApiTokCacheTick, 1u, __ATOMIC_RELAXED), __ATOMIC_RELAXED);
	memcpy(dst, TextPromptPrefix, (size_t)pfx_n * sizeof(uint32_t));
	memcpy(dst + pfx_n, ApiTokIdsPool[idx], (size_t)e->count * sizeof(uint32_t));
	if (in->chat && !opt->cache_point_count && e->cache_pt ) {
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
	uint32_t cnt, bytes;
	int32_t slot;
} ApiTokPrefixBase;

static void api_tok_prefix_cand_pool(
	uint32_t idx, const ApiPromptInput *in, ApiTokPrefixBase *base)
{
	ApiTokCacheSlot *e = &ApiTokCache[idx];
	if (e->chat != in->chat || e->bytes < 2048u || e->count < 64u || e->count > (1u << 20))
		return;
	if (in->bytes <= e->bytes || in->bytes - e->bytes > 16384u || e->bytes <= base->bytes)
		return;
	if (memcmp(ApiTokTextPool[idx], in->text, e->bytes) != 0)
		return;
	if (base->slot < 0)
		base->slot = api_pool_slot_claim(&ApiTokBaseBusy, 4u);
	if (base->slot >= 0) {
		base->toks = ApiTokBasePool[base->slot];
		memcpy(base->toks, ApiTokIdsPool[idx], (size_t)e->count * sizeof(uint32_t));
		base->cnt = e->count;
		base->bytes = e->bytes;
		__atomic_store_n(&e->tick, __atomic_add_fetch(&ApiTokCacheTick, 1u, __ATOMIC_RELAXED), __ATOMIC_RELAXED);
	}
}

static uint32_t api_tok_find_splice_back(const char *text, uint32_t base_bytes)
{
	uint32_t back = base_bytes > 768u ? base_bytes - 512u : 256u;
	while (back > 128u && base_bytes - back < 1024u && text[back] != '\n' && text[back] != ' ')
		back--;
	while (back > 0u && ((uint8_t)text[back] & 0xc0u) == 0x80u)
		back--;
	return back;
}

static uint32_t api_tok_unique_overlap(
	const uint32_t *base_toks, uint32_t base_cnt, const uint32_t *tail_ids, uint32_t tail_cnt)
{
	uint32_t k_max = base_cnt < tail_cnt ? base_cnt : tail_cnt, k_hit = 0u, matches = 0u, k;
	for (k = 16u; k <= k_max; ++k) {
		const uint32_t *sfx = base_toks + (base_cnt - k);
		if (sfx[0] == tail_ids[0] && sfx[k - 1u] == tail_ids[k - 1u] &&
				!memcmp(sfx, tail_ids, (size_t)k * sizeof(uint32_t))) {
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
	uint32_t tail_ids[18432];
	uint32_t k_hit = 0u;
	uint32_t *dst = 0;
	if (tail_b >= 18431u || !api_workspace_acquire(&ws, tail_b + 1u)) {
		api_pool_slot_release(&ApiTokBaseBusy, base->slot);
		return 0;
	}
	SparkTokenizerEncodingReset(&tenc);
	tenc.token_capacity = tail_b + 1u;
	tenc.token_ids = tail_ids;
	if (SparkTokenizerSidecarEncodeText(&Sidecar, in->text + back, tail_b, 0u, &ws, &tenc) ==
		SPARK_STATUS_OK)
		k_hit = api_tok_unique_overlap(base->toks, base->cnt, tail_ids, tenc.token_count);
	if (k_hit )
		dst = api_token_buf_alloc((base->cnt - k_hit) + tenc.token_count + pfx_n);
	if (dst ) {
		uint32_t tot = base->cnt - k_hit + tenc.token_count;
		SparkTokenizerEncoding fenc = {
			.token_ids = dst + pfx_n, .token_count = tot, .token_capacity = tot,
		};
		memcpy(dst, TextPromptPrefix, (size_t)pfx_n * sizeof(uint32_t));
		memcpy(dst + pfx_n, base->toks, (size_t)(base->cnt - k_hit) * sizeof(uint32_t));
		memcpy(dst + pfx_n + base->cnt - k_hit, tail_ids,
			(size_t)tenc.token_count * sizeof(uint32_t));
		if (in->chat && !opt->cache_point_count && in->suffix_off < in->bytes)
			api_set_chat_cache_pt(in, pfx_n, &ws, &fenc, opt);
		api_workspace_release(&ws);
		api_pool_slot_release(&ApiTokBaseBusy, base->slot);
		api_tok_slot_store_alloc(in, dst + pfx_n, tot, opt);
		in->prompt = dst;
		in->prompt_len = tot + pfx_n;
		return 1;
	}
	api_workspace_release(&ws);
	api_pool_slot_release(&ApiTokBaseBusy, base->slot);
	return 0;
}

static int32_t api_tok_cache_alloc(ApiPromptInput *in, uint32_t pfx_n, ApiOptions *opt)
{
	uint64_t h;
	ApiTokPrefixBase base = {0, 0u, 0u, -1};
	uint32_t i;
	if (in->bytes < 1024u || in->bytes > (1u << 20))
		return 0;
	h = api_fnv1a64(in->text, in->bytes);
	for (i = 0u; i < 8u; ++i) {
		if (!api_tok_pin_read(&ApiTokCache[i]))
			continue;
		if (api_tok_exact_hit_alloc(i, h, pfx_n, in, opt)) {
			api_tok_unpin_read(&ApiTokCache[i]);
			api_pool_slot_release(&ApiTokBaseBusy, base.slot);
			return 1;
		}
		api_tok_prefix_cand_pool(i, in, &base);
		api_tok_unpin_read(&ApiTokCache[i]);
	}
	if (!base.toks)
		return 0;
	return api_tok_splice_tail_alloc(in, pfx_n, opt, &base);
}

static int32_t api_decode_prompt_pool(
	const SparkJsonDocument *doc, int32_t pm, ApiPromptInput *in)
{
	int32_t slot = api_pool_slot_claim(&ApiPromptTextBusy, 8u);
	if (slot < 0)
		return 0;
	if (SparkJsonDecodeBytes(doc, pm, ApiPromptTextPool[slot],
			(uint32_t)sizeof(ApiPromptTextPool[0]), &in->bytes) != SPARK_STATUS_OK) {
		api_pool_slot_release(&ApiPromptTextBusy, slot);
		return 0;
	}
	in->text = ApiPromptTextPool[slot];
	return 1;
}

static void api_prompt_text_free(ApiPromptInput *in)
{
	uintptr_t p = (uintptr_t)in->text;
	uintptr_t base = (uintptr_t)&ApiPromptTextPool[0][0];
	if (in->text && p >= base && p < base + sizeof(ApiPromptTextPool))
		api_pool_slot_release(&ApiPromptTextBusy,
			(int32_t)((p - base) / sizeof(ApiPromptTextPool[0])));
	else
		free(in->text);
	in->text = 0;
}

static int32_t api_encode_prompt_alloc(ApiPromptInput *in, ApiOptions *options)
{
	SparkTokenizerWorkspace ws;
	SparkTokenizerEncoding enc;
	SparkStatus st;
	uint32_t pfx_n = !in->chat ? TextPromptPrefixCount : 0u;
	uint32_t *prompt;
	if (!in->bytes) {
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
	prompt = malloc(((size_t)in->bytes + 1u + pfx_n) * sizeof(uint32_t));
	if (!prompt || !api_workspace_acquire(&ws, in->bytes + 1u)) {
		api_prompt_text_free(in);
		free(prompt);
		send_response(in->fd, 500, "{\"error\":\"oom\"}");
		return 0;
	}
	SparkTokenizerEncodingReset(&enc);
	enc.token_capacity = in->bytes + 1u;
	enc.token_ids = prompt + pfx_n;
	st = SparkTokenizerSidecarEncodeText(&Sidecar, in->text, in->bytes, 0u, &ws, &enc);
	if (st == SPARK_STATUS_OK && in->chat &&
		!options->cache_point_count && in->suffix_off < in->bytes)
		api_set_chat_cache_pt(in, pfx_n, &ws, &enc, options);
	api_workspace_release(&ws);
	if (st == SPARK_STATUS_OK)
		api_tok_slot_store_alloc(in, prompt + pfx_n, enc.token_count, options);
	api_prompt_text_free(in);
	if (st != SPARK_STATUS_OK) {
		char err[160];
		free(prompt);
		snprintf(err, sizeof(err),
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
