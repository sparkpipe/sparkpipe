#ifndef MODEL_API_TOOLS_H
#define MODEL_API_TOOLS_H

#include "runtime/json_obj_iter.h"
#include "model_api_tok_cache.h"

#define API_MAX_PARSED_CALLS 32u
#define API_JSON_ARENA_SLOTS 8u
#define API_JSON_ARENA_TOKS (API_MAX_PROMPT_TOKENS + 4096u)
#define API_TOOL_ARGS_SLOTS 4u
#define API_TOOL_ARGS_CAP 524288u

static SparkJsonToken ApiJsonTokPool[API_JSON_ARENA_SLOTS][API_JSON_ARENA_TOKS];
static uint32_t ApiJsonTokBusy;
static char ApiToolArgsPool[API_TOOL_ARGS_SLOTS][API_TOOL_ARGS_CAP];
static uint32_t ApiToolArgsBusy;

static inline int32_t api_json_parse_doc(
	const char *s, size_t n, SparkJsonToken *inline_buf, uint32_t inline_cap, SparkJsonDocument *doc)
{
	SparkStatus st = SparkJsonParseInArena(s, n, inline_buf, inline_cap, doc);
	int32_t slot;
	if (st != SPARK_STATUS_CAPACITY_EXCEEDED)
		return st == SPARK_STATUS_OK ? 1 : 0;
	slot = api_pool_slot_claim(&ApiJsonTokBusy, API_JSON_ARENA_SLOTS);
	if (slot < 0)
		return 0;
	if (SparkJsonParseInArena(s, n, ApiJsonTokPool[slot], API_JSON_ARENA_TOKS, doc) == SPARK_STATUS_OK)
		return 1;
	api_pool_slot_release(&ApiJsonTokBusy, slot);
	SparkJsonDocumentReset(doc);
	return 0;
}

static inline void api_json_doc_close(SparkJsonDocument *doc)
{
	uintptr_t p, base;
	if (!doc)
		return;
	p = (uintptr_t)doc->tokens;
	base = (uintptr_t)&ApiJsonTokPool[0][0];
	if (doc->tokens && p >= base && p < base + sizeof(ApiJsonTokPool))
		api_pool_slot_release(&ApiJsonTokBusy,
			(int32_t)((p - base) / sizeof(ApiJsonTokPool[0])));
	SparkJsonDocumentReset(doc);
}
#define API_DSML_OPEN "<\xef\xbd\x9c" "DSML\xef\xbd\x9c"
#define API_DSML_CLOSE "</\xef\xbd\x9c" "DSML\xef\xbd\x9c"

typedef SparkDynText ApiDynBuf;

typedef struct ApiSlice {
	const char *ptr;
	size_t len;
} ApiSlice;

typedef struct ApiParsedCall {
	char name[256];
	char *args_json;
} ApiParsedCall;

typedef struct ApiParsedTools {
	uint32_t call_count, prefix_bytes, arena_used, heap_mask;
	ApiParsedCall calls[API_MAX_PARSED_CALLS];
	char arena[16384];
} ApiParsedTools;

typedef struct ApiLocalBuf {
	size_t len;
	char buf[16384];
} ApiLocalBuf;

typedef struct ApiParamBuildCtx {
	ApiLocalBuf args;
	uint32_t count;
	const ApiToolSchema *schema;
	const char *fname;
} ApiParamBuildCtx;

typedef struct ApiToolSseState {
	int32_t fd;
	ApiRequest *req;
	ApiStream stream;
	ApiDynBuf raw;
	size_t emitted;
	uint32_t hold_tag, first_ev;
} ApiToolSseState;

#define api_ptr_free free

#define api_dyn_buf_free spark_dyn_text_free
#define api_dyn_push_bytes spark_dyn_text_push_bytes
#define api_dyn_push_cstr spark_dyn_text_push_cstr

static int32_t api_jobj(const SparkJsonDocument *d, int32_t t)
{
	return t >= 0 && SparkJsonTokenIsType(d, t, SPARK_JSON_TOKEN_OBJECT);
}

static int32_t api_dyn_push_escaped(ApiDynBuf *b, const char *s, size_t n)
{
	size_t worst = n * 6u + 8u, elen = 0u;
	if (b->length + worst > b->capacity && !spark_dyn_text_grow_alloc(b, b->length + worst))
		return 0;
	if (!SparkJsonAppendEscaped(b->bytes + b->length, b->capacity - b->length, &elen, s, n))
		return 0;
	b->length += elen;
	b->bytes[b->length] = '\0';
	return 1;
}

static int32_t api_lbuf_push_bytes_alloc(ApiLocalBuf *b, const char *s, size_t n)
{
	if (n > sizeof(b->buf) - 1u - b->len)
		return 0;
	if (n)
		memcpy(b->buf + b->len, s, n);
	b->len += n;
	b->buf[b->len] = '\0';
	return 1;
}

static int32_t api_lbuf_push_cstr_alloc(ApiLocalBuf *b, const char *s)
{
	return api_lbuf_push_bytes_alloc(b, s, strlen(s));
}

static int32_t api_lbuf_push_esc_alloc(ApiLocalBuf *b, const char *s, size_t n)
{
	size_t el = 0u;
	if (!SparkJsonAppendEscaped(b->buf + b->len, sizeof(b->buf) - b->len, &el, s, n))
		return 0;
	b->len += el;
	b->buf[b->len] = '\0';
	return 1;
}

static char *api_pt_dup_arena_alloc(ApiParsedTools *pt, uint32_t idx, const char *s, size_t n)
{
	char *dst;
	if (n + 1u <= sizeof(pt->arena) - pt->arena_used) {
		dst = pt->arena + pt->arena_used;
		pt->arena_used += (uint32_t)(n + 1u);
		if (n )
			memcpy(dst, s, n);
		dst[n] = '\0';
		return dst;
	}
	dst = malloc(n + 1u);
	if (dst) {
		if (n)
			memcpy(dst, s, n);
		dst[n] = '\0';
		pt->heap_mask |= (1u << idx);
	}
	return dst;
}

static uint32_t api_type_name_mask(const SparkJsonDocument *doc, int32_t tok)
{
	static const char *const names[6] = {"string", "integer", "number", "boolean", "array", "object"};
	uint32_t i;
	if (!SparkJsonTokenIsType(doc, tok, SPARK_JSON_TOKEN_STRING))
		return 0u;
	for (i = 0u; i < 6u; ++i) {
		if (SparkJsonStringEquals(doc, tok, names[i]))
			return 1u << i;
	}
	return 0u;
}

static uint32_t api_prop_type_mask(const SparkJsonDocument *doc, int32_t prop_obj)
{
	int32_t t = SparkJsonFindObjectMember(doc, prop_obj, "type");
	uint32_t mask = 0u, n, i;
	if (t < 0)
		return 0u;
	if (SparkJsonTokenIsType(doc, t, SPARK_JSON_TOKEN_STRING))
		return api_type_name_mask(doc, t);
	if (!SparkJsonTokenIsType(doc, t, SPARK_JSON_TOKEN_ARRAY))
		return 0u;
	n = SparkJsonGetArrayElementCount(doc, t);
	for (i = 0u; i < n; i++)
		mask |= api_type_name_mask(doc, SparkJsonGetArrayElement(doc, t, i));
	return mask;
}

static int32_t api_copy_ident_trunc_alloc(
	const SparkJsonDocument *doc, int32_t tok, char *dst, size_t cap)
{
	char tmp[512];
	uint32_t len = 0u;
	if (tok < 0 || !SparkJsonTokenIsType(doc, tok, SPARK_JSON_TOKEN_STRING))
		return 0;
	if (SparkJsonDecodeToBuffer(doc, tok, tmp, sizeof(tmp), &len) == SPARK_STATUS_OK) {
		if (len >= cap)
			len = (uint32_t)(cap - 1u);
		memcpy(dst, tmp, len);
		dst[len] = '\0';
		return 1;
	}
	return 0;
}

static void api_extract_func_props_alloc(
	const SparkJsonDocument *doc, int32_t props_obj, ApiToolFuncSpec *fn)
{
	int32_t key_tok = doc->tokens[props_obj].child_count >= 2u ? props_obj + 1 : -1;
	while (key_tok >= 0 && fn->param_count < API_MAX_TOOL_PARAMS) {
		int32_t val_tok = key_tok + 1;
		if (val_tok >= (int32_t)doc->token_count)
			break;
		if (api_jobj(doc, val_tok)) {
			ApiToolParamSpec *ps = &fn->params[fn->param_count];
			if (api_copy_ident_trunc_alloc(doc, key_tok, ps->name, sizeof(ps->name))) {
				ps->type_mask = api_prop_type_mask(doc, val_tok);
				fn->param_count++;
			}
		}
		key_tok = spark_json_next_obj_key(doc, props_obj, val_tok);
	}
}

static void api_extract_one_tool_alloc(
	const SparkJsonDocument *doc, int32_t item, ApiToolSchema *schema)
{
	int32_t fn_obj, nm, params, props;
	ApiToolFuncSpec *dst;
	if (schema->func_count >= API_MAX_TOOLS || !api_jobj(doc, item))
		return;
	fn_obj = SparkJsonFindObjectMember(doc, item, "function");
	if (!api_jobj(doc, fn_obj))
		fn_obj = item;
	nm = SparkJsonFindObjectMember(doc, fn_obj, "name");
	dst = &schema->funcs[schema->func_count];
	if (!api_copy_ident_trunc_alloc(doc, nm, dst->name, sizeof(dst->name)))
		return;
	params = SparkJsonFindObjectMember(doc, fn_obj, "parameters");
	props = api_jobj(doc, params)
		? SparkJsonFindObjectMember(doc, params, "properties") : -1;
	if (api_jobj(doc, props))
		api_extract_func_props_alloc(doc, props, dst);
	schema->func_count++;
}

static uint32_t api_doc_has_hist_calls(const SparkJsonDocument *doc, int32_t root)
{
	int32_t msgs = SparkJsonFindObjectMember(doc, root, "messages");
	uint32_t count, i;
	if (msgs < 0 || !SparkJsonTokenIsType(doc, msgs, SPARK_JSON_TOKEN_ARRAY))
		return 0u;
	count = SparkJsonGetArrayElementCount(doc, msgs);
	for (i = 0u; i < count; i++) {
		int32_t m = SparkJsonGetArrayElement(doc, msgs, i);
		if (api_jobj(doc, m) &&
			SparkJsonFindObjectMember(doc, m, "tool_calls") >= 0)
			return 1u;
	}
	return 0u;
}

static ApiToolSchema *api_tool_schema_parse_alloc(const SparkJsonDocument *doc, int32_t root)
{
	int32_t tools_tok = root >= 0 ? SparkJsonFindObjectMember(doc, root, "tools") : -1;
	int32_t tc_tok = root >= 0 ? SparkJsonFindObjectMember(doc, root, "tool_choice") : -1;
	uint32_t choice_none = (tc_tok >= 0 && SparkJsonTokenIsType(doc, tc_tok, SPARK_JSON_TOKEN_STRING) &&
		SparkJsonStringEquals(doc, tc_tok, "none")) ? 1u : 0u;
	uint32_t has_tools = (tools_tok >= 0 && SparkJsonTokenIsType(doc, tools_tok, SPARK_JSON_TOKEN_ARRAY) &&
		SparkJsonGetArrayElementCount(doc, tools_tok) > 0u) ? 1u : 0u;
	uint32_t has_hist = root >= 0 ? api_doc_has_hist_calls(doc, root) : 0u;
	ApiToolSchema *schema;
	uint32_t n, i;
	if (choice_none || (!has_tools && !has_hist))
		return 0;
	schema = calloc(1u, sizeof(*schema));
	if (!schema)
		return 0;
	schema->parse_enabled = 1u;
	n = has_tools ? SparkJsonGetArrayElementCount(doc, tools_tok) : 0u;
	for (i = 0u; i < n; i++)
		api_extract_one_tool_alloc(doc, SparkJsonGetArrayElement(doc, tools_tok, i), schema);
	return schema;
}

static const ApiToolFuncSpec *api_find_tool_func(const ApiToolSchema *schema, const char *name)
{
	uint32_t i;
	if (!schema || !name)
		return 0;
	for (i = 0u; i < schema->func_count; i++) {
		if (!strcmp(schema->funcs[i].name, name))
			return &schema->funcs[i];
	}
	return 0;
}

static uint32_t api_lookup_param_mask(
	const ApiToolSchema *schema, const char *func_name, ApiSlice param_key)
{
	const ApiToolFuncSpec *fn = api_find_tool_func(schema, func_name);
	uint32_t i;
	if (!fn || !param_key.len)
		return 0u;
	for (i = 0u; i < fn->param_count; i++) {
		if (strlen(fn->params[i].name) == param_key.len &&
			!memcmp(fn->params[i].name, param_key.ptr, param_key.len))
			return fn->params[i].type_mask;
	}
	return 0u;
}

static int32_t api_is_ws(char c)
{
	return (c == ' ' || c == '\t' || c == '\n' || c == '\r');
}

static void api_trim_slice(ApiSlice *sl)
{
	while (sl->len > 0u && api_is_ws(*sl->ptr)) {
		sl->ptr++;
		sl->len--;
	}
	while (sl->len > 0u && api_is_ws(sl->ptr[sl->len - 1u]))
		sl->len--;
}

static void api_strip_param_newlines(ApiSlice *sl)
{
	if (sl->len >= 2u && sl->ptr[0] == '\r' && sl->ptr[1] == '\n')
		*sl = (ApiSlice){sl->ptr + 2, sl->len - 2u};
	else if (sl->len && sl->ptr[0] == '\n')
		*sl = (ApiSlice){sl->ptr + 1, sl->len - 1u};
	if (sl->len && sl->ptr[sl->len - 1u] == '\n')
		sl->len -= (sl->len >= 2u && sl->ptr[sl->len - 2u] == '\r') ? 2u : 1u;
}

static size_t api_scan_digits(const char *s, size_t i, size_t n)
{
	while (i < n && s[i] >= '0' && s[i] <= '9')
		i++;
	return i;
}

static int32_t api_scan_frac_exp(const char *s, size_t n, size_t *pos, uint32_t *has_frac)
{
	size_t i = *pos, d_end;
	if (i < n && s[i] == '.') {
		*has_frac = 1u;
		d_end = api_scan_digits(s, i + 1u, n);
		if (d_end == i + 1u)
			return 0;
		i = d_end;
	}
	if (i < n && (s[i] == 'e' || s[i] == 'E')) {
		*has_frac = 1u;
		i++;
		if (i < n && (s[i] == '+' || s[i] == '-'))
			i++;
		d_end = api_scan_digits(s, i, n);
		if (d_end == i)
			return 0;
		i = d_end;
	}
	*pos = i;
	return 1;
}

static int32_t api_valid_json_number(const char *s, size_t n, uint32_t int_only)
{
	size_t i = 0u, d_end;
	uint32_t has_frac = 0u;
	if (!n || n > 64u)
		return 0;
	if (s[i] == '-')
		i++;
	if (s[i] == '0' && api_scan_digits(s, i + 1u, n) > i + 1u)
		return 0;
	d_end = api_scan_digits(s, i, n);
	if (d_end == i)
		return 0;
	i = d_end;
	if (!api_scan_frac_exp(s, n, &i, &has_frac) || i != n)
		return 0;
	return (!int_only || !has_frac);
}

static int32_t api_valid_json_compound_arena(const char *s, size_t n, SparkJsonTokenType kind)
{
	SparkJsonToken tok_buf[512];
	SparkJsonDocument doc;
	int32_t root, ok = 0;
	if (n < 2u)
		return 0;
	if (api_json_parse_doc(s, n, tok_buf, 512u, &doc)) {
		root = SparkJsonGetRootToken(&doc);
		ok = (root >= 0 && SparkJsonTokenIsType(&doc, root, kind)) ? 1 : 0;
	}
	api_json_doc_close(&doc);
	return ok;
}

static int32_t api_try_compound_val_alloc(ApiLocalBuf *out, uint32_t mask, ApiSlice tr)
{
	int32_t want_arr = ((mask & API_PTYPE_ARR) != 0u ||
		(!mask && tr.len >= 2u && tr.ptr[0] == '[')) ? 1 : 0;
	int32_t want_obj = ((mask & API_PTYPE_OBJ) != 0u ||
		(!mask && tr.len >= 2u && tr.ptr[0] == '{')) ? 1 : 0;
	if (want_arr && api_valid_json_compound_arena(tr.ptr, tr.len, SPARK_JSON_TOKEN_ARRAY))
		return api_lbuf_push_bytes_alloc(out, tr.ptr, tr.len);
	if (want_obj && api_valid_json_compound_arena(tr.ptr, tr.len, SPARK_JSON_TOKEN_OBJECT))
		return api_lbuf_push_bytes_alloc(out, tr.ptr, tr.len);
	return -1;
}

static int32_t api_push_typed_val_alloc(ApiLocalBuf *out, uint32_t mask, ApiSlice raw)
{
	ApiSlice tr = raw;
	int32_t cmp;
	api_trim_slice(&tr);
	if ((mask & API_PTYPE_BOOL) != 0u) {
		if (tr.len == 4u && !strncasecmp(tr.ptr, "true", 4u))
			return api_lbuf_push_cstr_alloc(out, "true");
		if (tr.len == 5u && !strncasecmp(tr.ptr, "false", 5u))
			return api_lbuf_push_cstr_alloc(out, "false");
	}
	if ((mask & API_PTYPE_INT) != 0u && api_valid_json_number(tr.ptr, tr.len, 1u))
		return api_lbuf_push_bytes_alloc(out, tr.ptr, tr.len);
	if ((mask & API_PTYPE_NUM) != 0u && api_valid_json_number(tr.ptr, tr.len, 0u))
		return api_lbuf_push_bytes_alloc(out, tr.ptr, tr.len);
	cmp = api_try_compound_val_alloc(out, mask, tr);
	if (cmp >= 0)
		return cmp;
	return api_lbuf_push_cstr_alloc(out, "\"") &&
		api_lbuf_push_esc_alloc(out, raw.ptr, raw.len) &&
		api_lbuf_push_cstr_alloc(out, "\"");
}

static const char *api_mem_find(const char *hay, size_t hay_len, const char *needle)
{
	size_t nlen = strlen(needle);
	size_t i;
	if (!nlen || hay_len < nlen)
		return 0;
	for (i = 0u; i + nlen <= hay_len; i++) {
		if (hay[i] == needle[0] && !memcmp(hay + i, needle, nlen))
			return hay + i;
	}
	return 0;
}

static int32_t api_matching_quote_pair(ApiSlice sl)
{
	return sl.len >= 2u && (sl.ptr[0] == '"' || sl.ptr[0] == '\'') &&
		sl.ptr[sl.len - 1u] == sl.ptr[0];
}

static int32_t api_normalize_func_name(
	const ApiToolSchema *schema, ApiSlice sl, char *dst, size_t cap)
{
	size_t pn = sizeof("call ") - 1u;
	api_trim_slice(&sl);
	if (api_matching_quote_pair(sl)) {
		sl.ptr++;
		sl.len -= 2u;
	}
	if (!sl.len || sl.len >= cap)
		return 0;
	if (sl.len > pn && !strncmp(sl.ptr, "call ", pn)) {
		memcpy(dst, sl.ptr + pn, sl.len - pn);
		dst[sl.len - pn] = '\0';
		if (!schema || !schema->func_count || api_find_tool_func(schema, dst) != 0)
			return 1;
	}
	memcpy(dst, sl.ptr, sl.len);
	dst[sl.len] = '\0';
	return 1;
}

static int32_t api_push_kv_pair_alloc(ApiParamBuildCtx *ctx, ApiSlice key, ApiSlice val)
{
	uint32_t mask;
	int32_t ok;
	api_trim_slice(&key);
	if (!key.len)
		return 0;
	mask = api_lookup_param_mask(ctx->schema, ctx->fname, key);
	ok = (!ctx->count || api_lbuf_push_cstr_alloc(&ctx->args, ",")) &&
		api_lbuf_push_cstr_alloc(&ctx->args, "\"") &&
		api_lbuf_push_esc_alloc(&ctx->args, key.ptr, key.len) &&
		api_lbuf_push_cstr_alloc(&ctx->args, "\":") &&
		api_push_typed_val_alloc(&ctx->args, mask, val);
	if (ok )
		ctx->count++;
	return ok;
}

static int32_t api_record_call_arena(
	ApiParsedTools *pt, const char *name, const char *args, size_t alen)
{
	uint32_t idx = pt->call_count;
	char *acopy;
	if (!name || name[0] == '\0' || !args || idx >= API_MAX_PARSED_CALLS)
		return 0;
	acopy = api_pt_dup_arena_alloc(pt, idx, args, alen);
	if (!acopy)
		return 0;
	snprintf(pt->calls[idx].name, sizeof(pt->calls[idx].name), "%s", name);
	pt->calls[idx].args_json = acopy;
	pt->call_count++;
	return 1;
}

static int32_t api_parse_tagged_params_alloc(
	const ApiToolSchema *schema, const char *fname, ApiSlice body, int32_t dsml, ApiParsedTools *pt);

static int32_t api_parse_func_block_alloc(
	const ApiToolSchema *schema, ApiSlice blk, ApiParsedTools *pt)
{
	size_t pos = 0u;
	int32_t added = 0;
	while (pos < blk.len) {
		const char *fs = api_mem_find(blk.ptr + pos, blk.len - pos, "<function=");
		const char *gt;
		const char *fe;
		char fname[256];
		if (!fs)
			break;
		gt = memchr(fs + 10, '>', (size_t)(blk.ptr + blk.len - (fs + 10)));
		fe = gt ? api_mem_find(gt + 1, (size_t)(blk.ptr + blk.len - (gt + 1)), "</function>") : 0;
		if (!gt || !fe)
			break;
		if (api_normalize_func_name(schema, (ApiSlice){fs + 10, (size_t)(gt - (fs + 10))},
				fname, sizeof(fname)))
			added += api_parse_tagged_params_alloc(
				schema, fname, (ApiSlice){gt + 1, (size_t)(fe - (gt + 1))}, 0, pt);
		pos = (size_t)((fe + 11) - blk.ptr);
	}
	return added > 0;
}

static int32_t api_record_json_args_arena(
	ApiParsedTools *pt, const char *fname, const SparkJsonDocument *doc, int32_t fn_obj)
{
	int32_t args = SparkJsonFindObjectMember(doc, fn_obj, "arguments");
	uint32_t alen = 0u;
	if (args < 0)
		args = SparkJsonFindObjectMember(doc, fn_obj, "parameters");
	if (args >= 0 && SparkJsonTokenIsType(doc, args, SPARK_JSON_TOKEN_STRING)) {
		char sbuf[8192];
		SparkStatus st = SparkJsonDecodeToBuffer(doc, args, sbuf, sizeof(sbuf), &alen);
		int32_t slot, ok = 0;
		if (st == SPARK_STATUS_OK)
			return api_record_call_arena(pt, fname, sbuf, alen);
		if (st != SPARK_STATUS_CAPACITY_EXCEEDED)
			return 0;
		slot = api_pool_slot_claim(&ApiToolArgsBusy, API_TOOL_ARGS_SLOTS);
		if (slot < 0)
			return 0;
		if (SparkJsonDecodeToBuffer(doc, args, ApiToolArgsPool[slot], API_TOOL_ARGS_CAP, &alen) == SPARK_STATUS_OK)
			ok = api_record_call_arena(pt, fname, ApiToolArgsPool[slot], alen);
		api_pool_slot_release(&ApiToolArgsBusy, slot);
		return ok;
	}
	if (api_jobj(doc, args)) {
		const SparkJsonToken *tk = &doc->tokens[args];
		return api_record_call_arena(pt, fname, doc->text + tk->start, (size_t)(tk->end - tk->start));
	}
	return api_record_call_arena(pt, fname, "{}", 2u);
}

static int32_t api_parse_json_call_alloc(
	const ApiToolSchema *schema, ApiSlice blk, ApiParsedTools *pt)
{
	SparkJsonToken tok_buf[512];
	SparkJsonDocument doc;
	int32_t root, fn_obj, nm;
	char raw_name[256];
	char fname[256];
	uint32_t nlen = 0u;
	int32_t ok = 0;
	api_trim_slice(&blk);
	if (blk.len < 2u || blk.ptr[0] != '{')
		return 0;
	if (!api_json_parse_doc(blk.ptr, blk.len, tok_buf, 512u, &doc))
		return 0;
	root = SparkJsonGetRootToken(&doc);
	fn_obj = root >= 0 ? SparkJsonFindObjectMember(&doc, root, "function") : -1;
	if (!api_jobj(&doc, fn_obj))
		fn_obj = root;
	nm = fn_obj >= 0 ? SparkJsonFindObjectMember(&doc, fn_obj, "name") : -1;
	if (nm >= 0 && SparkJsonDecodeToBuffer(&doc, nm, raw_name, sizeof(raw_name), &nlen) == SPARK_STATUS_OK &&
			api_normalize_func_name(schema, (ApiSlice){raw_name, nlen}, fname, sizeof(fname)))
		ok = api_record_json_args_arena(pt, fname, &doc, fn_obj);
	api_json_doc_close(&doc);
	return ok;
}

static int32_t api_extract_quoted_name(ApiSlice tag, ApiSlice *out)
{
	const char *nm = api_mem_find(tag.ptr, tag.len, "name=");
	char q;
	const char *end;
	if (!nm || (size_t)(nm + 6 - tag.ptr) > tag.len)
		return 0;
	nm += 5;
	q = *nm;
	if (q != '"' && q != '\'')
		return 0;
	nm++;
	end = memchr(nm, q, (size_t)(tag.ptr + tag.len - nm));
	if (!end)
		return 0;
	out->ptr = nm;
	out->len = (size_t)(end - nm);
	return 1;
}

static const char *api_find_dsml_tag(
	ApiSlice s, const char *pfx, const char *kw, const char **after)
{
	size_t pl = strlen(pfx);
	size_t kl = strlen(kw);
	size_t pos = 0u;
	while (pos < s.len) {
		const char *h = api_mem_find(s.ptr + pos, s.len - pos, pfx);
		const char *p;
		if (!h)
			return 0;
		p = h + pl;
		while ((size_t)(p - s.ptr) < s.len && *p == ' ')
			p++;
		if ((size_t)(s.ptr + s.len - p) >= kl && !memcmp(p, kw, kl)) {
			*after = p + kl;
			return h;
		}
		pos = (size_t)((h + pl) - s.ptr);
	}
	return 0;
}

static const char *api_find_dsml_close(
	ApiSlice s, const char *dsml_kw, const char *xml_end, const char **after)
{
	const char *p = api_find_dsml_tag(s, API_DSML_CLOSE, dsml_kw, after);
	if (!p) {
		p = api_mem_find(s.ptr, s.len, xml_end);
		if (p )
			*after = p + strlen(xml_end);
	}
	return p;
}

static int32_t api_next_param_kv(
	ApiSlice body, size_t *pos, int32_t dsml, ApiSlice *key, ApiSlice *val)
{
	const char *pa = 0, *ea = 0, *gt, *pe;
	ApiSlice rem = {body.ptr + *pos, body.len - *pos};
	const char *ps = dsml
		? api_find_dsml_tag(rem, API_DSML_OPEN, "parameter", &pa)
		: api_mem_find(rem.ptr, rem.len, "<parameter=");
	if (!ps)
		return 0;
	if (!dsml)
		pa = ps + 11;
	gt = memchr(pa, '>', (size_t)(body.ptr + body.len - pa));
	if (!gt)
		return -1;
	pe = dsml
		? api_find_dsml_close((ApiSlice){gt + 1, (size_t)(body.ptr + body.len - (gt + 1))},
			"parameter>", "</parameter>", &ea)
		: api_mem_find(gt + 1, (size_t)(body.ptr + body.len - (gt + 1)), "</parameter>");
	if (!pe)
		return -1;
	if (!dsml) {
		*key = (ApiSlice){pa, (size_t)(gt - pa)};
		ea = pe + 12;
	} else if (!api_extract_quoted_name((ApiSlice){pa, (size_t)(gt - pa)}, key)) {
		return -1;
	}
	*val = (ApiSlice){gt + 1, (size_t)(pe - (gt + 1))};
	api_strip_param_newlines(val);
	*pos = (size_t)(ea - body.ptr);
	return 1;
}

static int32_t api_parse_tagged_params_alloc(
	const ApiToolSchema *schema, const char *fname, ApiSlice body, int32_t dsml, ApiParsedTools *pt)
{
	ApiParamBuildCtx ctx;
	size_t pos = 0u;
	ctx.args.len = 0u;
	ctx.count = 0u;
	ctx.schema = schema;
	ctx.fname = fname;
	if (!api_lbuf_push_cstr_alloc(&ctx.args, "{"))
		return 0;
	while (pos < body.len) {
		ApiSlice key = {0, 0u}, val = {0, 0u};
		int32_t st = api_next_param_kv(body, &pos, dsml, &key, &val);
		if (!st)
			break;
		if (st < 0 || !api_push_kv_pair_alloc(&ctx, key, val))
			return 0;
	}
	return api_lbuf_push_cstr_alloc(&ctx.args, "}") &&
		api_record_call_arena(pt, fname, ctx.args.buf, ctx.args.len);
}

static void api_parse_one_dsml_alloc(
	const ApiToolSchema *schema, ApiSlice tag, ApiSlice body, ApiParsedTools *pt)
{
	ApiSlice nm = {0, 0u};
	char fname[256];
	if (api_extract_quoted_name(tag, &nm) &&
		api_normalize_func_name(schema, nm, fname, sizeof(fname)))
		api_parse_tagged_params_alloc(schema, fname, body, 1, pt);
}

static int32_t api_parse_dsml_calls_alloc(
	const ApiToolSchema *schema, ApiSlice text, ApiParsedTools *pt, size_t *first_off)
{
	size_t pos = 0u;
	const char *ba = 0;
	const char *blk = api_find_dsml_tag(text, API_DSML_OPEN, "function_calls>", &ba);
	if (!blk)
		blk = api_find_dsml_tag(text, API_DSML_OPEN, "calls>", &ba);
	while (pos < text.len) {
		const char *ia = 0;
		const char *ea = 0;
		const char *is = api_find_dsml_tag((ApiSlice){text.ptr + pos, text.len - pos},
			API_DSML_OPEN, "invoke", &ia);
		const char *gt;
		const char *ie;
		if (!is)
			break;
		if (!pt->call_count)
			*first_off = (blk && blk < is) ? (size_t)(blk - text.ptr) : (size_t)(is - text.ptr);
		gt = memchr(ia, '>', (size_t)(text.ptr + text.len - ia));
		ie = gt ? api_find_dsml_close((ApiSlice){gt + 1, (size_t)(text.ptr + text.len - (gt + 1))},
			"invoke>", "</invoke>", &ea) : 0;
		if (!gt || !ie)
			break;
		api_parse_one_dsml_alloc(schema, (ApiSlice){ia, (size_t)(gt - ia)},
			(ApiSlice){gt + 1, (size_t)(ie - (gt + 1))}, pt);
		pos = (size_t)(ea - text.ptr);
	}
	return pt->call_count > 0u;
}

static void api_parsed_tools_free(ApiParsedTools *pt)
{
	uint32_t i;
	for (i = 0u; i < pt->call_count; i++) {
		if ((pt->heap_mask & (1u << i)) != 0u)
			free(pt->calls[i].args_json);
	}
	memset(pt, 0, offsetof(ApiParsedTools, calls));
}

static uint32_t api_trimmed_prefix_len(const char *text, size_t first_off)
{
	size_t n = first_off, i = 0u;
	while (i < n && api_is_ws(text[i]))
		i++;
	if (i == n)
		return 0u;
	while (n > 0u && api_is_ws(text[n - 1u]))
		n--;
	return (uint32_t)n;
}

static void api_scan_tagged_calls_alloc(
	const ApiToolSchema *schema, ApiSlice text, ApiParsedTools *pt, size_t *first_off)
{
	size_t pos = 0u;
	while (pos < text.len) {
		const char *ts = api_mem_find(text.ptr + pos, text.len - pos, "<tool_call>");
		const char *te;
		ApiSlice inner;
		if (!ts)
			break;
		te = api_mem_find(ts + 11, (size_t)(text.ptr + text.len - (ts + 11)), "</tool_call>");
		if (!te)
			break;
		if (!pt->call_count)
			*first_off = (size_t)(ts - text.ptr);
		inner = (ApiSlice){ts + 11, (size_t)(te - (ts + 11))};
		if (!api_parse_func_block_alloc(schema, inner, pt))
			api_parse_json_call_alloc(schema, inner, pt);
		pos = (size_t)((te + 12) - text.ptr);
	}
}

static int32_t api_tool_parse_alloc(
	const ApiToolSchema *schema, const char *text, uint32_t text_bytes, ApiParsedTools *pt)
{
	size_t first_off = text_bytes;
	const char *fs;
	memset(pt, 0, offsetof(ApiParsedTools, calls));
	if (!text || !text_bytes)
		return 0;
	api_scan_tagged_calls_alloc(schema, (ApiSlice){text, text_bytes}, pt, &first_off);
	fs = !pt->call_count ? api_mem_find(text, text_bytes, "<function=") : 0;
	if (fs ) {
		first_off = (size_t)(fs - text);
		api_parse_func_block_alloc(schema, (ApiSlice){fs, text_bytes - first_off}, pt);
	}
	if (!pt->call_count)
		api_parse_dsml_calls_alloc(schema, (ApiSlice){text, text_bytes}, pt, &first_off);
	if (pt->call_count > 0u)
		pt->prefix_bytes = api_trimmed_prefix_len(text, first_off);
	return pt->call_count > 0u;
}

static int32_t api_append_one_tool_call(
	ApiDynBuf *out, uint64_t req_id, uint32_t idx, const ApiParsedCall *c, int32_t with_index)
{
	char hdr[96], ipfx[24] = "";
	if (!with_index && idx && !api_dyn_push_cstr(out, ","))
		return 0;
	if (with_index)
		snprintf(ipfx, sizeof(ipfx), "\"index\":%u,", idx);
	snprintf(hdr, sizeof(hdr), "{%s\"id\":\"call_%" PRIu64 "_%u\",\"type\":\"function\","
		"\"function\":{\"name\":\"", ipfx, req_id, idx);
	return api_dyn_push_cstr(out, hdr) &&
		api_dyn_push_escaped(out, c->name, strlen(c->name)) &&
		api_dyn_push_cstr(out, "\",\"arguments\":\"") &&
		api_dyn_push_escaped(out, c->args_json, strlen(c->args_json)) &&
		api_dyn_push_cstr(out, "\"}}");
}

static int32_t api_build_tool_msg_alloc(
	uint64_t req_id, const char *text, const ApiParsedTools *pt, char **msg_out)
{
	ApiDynBuf out = {0, 0u, 0u};
	uint32_t i;
	int32_t ok = api_dyn_push_cstr(&out, "{\"role\":\"assistant\",\"content\":");
	if (ok && !pt->prefix_bytes)
		ok = api_dyn_push_cstr(&out, "null");
	else if (ok )
		ok = api_dyn_push_cstr(&out, "\"") &&
			api_dyn_push_escaped(&out, text, pt->prefix_bytes) &&
			api_dyn_push_cstr(&out, "\"");
	ok = ok && api_dyn_push_cstr(&out, ",\"tool_calls\":[");
	for (i = 0u; ok && i < pt->call_count; i++)
		ok = api_append_one_tool_call(&out, req_id, i, &pt->calls[i], 0);
	ok = ok && api_dyn_push_cstr(&out, "]}");
	if (!ok) {
		api_dyn_buf_free(&out);
		return 0;
	}
	*msg_out = out.bytes;
	return 1;
}

#include "model_api_tool_sse.h"

#endif
