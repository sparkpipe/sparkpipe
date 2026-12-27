#ifndef MODEL_API_TOOLS_H
#define MODEL_API_TOOLS_H
#include "model_api_arena.h"

#include "runtime/json_obj_iter.h"
#include "model_api_tok_cache.h"

#define API_MAX_PARSED_CALLS 32u
#define API_DSML_OPEN "<\xef\xbd\x9c" "DSML\xef\xbd\x9c"
#define API_DSML_CLOSE "</\xef\xbd\x9c" "DSML\xef\xbd\x9c"

typedef SparkDynText ApiDynBuf;

typedef struct ApiSlice {
	const char *ptr;
	size_t len;
} ApiSlice;

typedef struct ApiParsedCall {
	char *name;
	char *args_json;
} ApiParsedCall;

typedef struct ApiParsedTools {
	uint32_t call_count, prefix_bytes;
	ApiParsedCall calls[API_MAX_PARSED_CALLS];
} ApiParsedTools;

typedef struct ApiParamBuildCtx {
	ApiDynBuf args;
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
	uint32_t hold_tag;
	uint32_t first_ev;
} ApiToolSseState;

static void api_ptr_free(void *ptr)
{
	api_arena_release(ptr);
}

static void api_dyn_buf_free(ApiDynBuf *t)
{
	api_arena_release(t->bytes);
	t->bytes = 0;
	t->length = 0u;
	t->capacity = 0u;
}

static int32_t api_dyn_grow_arena(ApiDynBuf *t, size_t needed)
{
	size_t cap = t->capacity != 0u ? t->capacity : 256u;
	char *grown;
	while (needed > cap)
		cap = cap <= SIZE_MAX / 2u ? cap * 2u : needed;
	grown = (char *)api_arena_grow(t->bytes, t->capacity, cap);
	if (grown == 0)
		return 0;
	t->bytes = grown;
	t->capacity = cap;
	return 1;
}

static int32_t api_dyn_push_bytes(ApiDynBuf *t, const char *s, size_t n)
{
	if (s == 0)
		return 1;
	if (n > SIZE_MAX - 1u || t->length > SIZE_MAX - 1u - n)
		return 0;
	if (t->length + n + 1u > t->capacity && !api_dyn_grow_arena(t, t->length + n + 1u))
		return 0;
	if (n != 0u)
		memcpy(t->bytes + t->length, s, n);
	t->length += n;
	t->bytes[t->length] = '\0';
	return 1;
}

static int32_t api_dyn_push_cstr(ApiDynBuf *t, const char *s)
{
	return s == 0 ? 1 : api_dyn_push_bytes(t, s, strlen(s));
}

static int32_t api_dyn_push_escaped(ApiDynBuf *b, const char *s, size_t n)
{
	size_t worst = n * 6u + 8u;
	size_t elen = 0u;
	if (b->length + worst > b->capacity && !api_dyn_grow_arena(b, b->length + worst))
		return 0;
	if (!SparkJsonAppendEscaped(b->bytes + b->length, b->capacity - b->length, &elen, s, n))
		return 0;
	b->length += elen;
	b->bytes[b->length] = '\0';
	return 1;
}

static char *api_slice_dup_alloc(const char *s, size_t n)
{
	char *out = (char *)api_arena_alloc(n + 1u);
	if (out == 0)
		return 0;
	if (n != 0u)
		memcpy(out, s, n);
	out[n] = '\0';
	return out;
}

static uint32_t api_type_name_mask(const SparkJsonDocument *doc, int32_t tok)
{
	if (!SparkJsonTokenIsType(doc, tok, SPARK_JSON_TOKEN_STRING))
		return 0u;
	if (SparkJsonStringEquals(doc, tok, "string"))
		return API_PTYPE_STR;
	if (SparkJsonStringEquals(doc, tok, "integer"))
		return API_PTYPE_INT;
	if (SparkJsonStringEquals(doc, tok, "number"))
		return API_PTYPE_NUM;
	if (SparkJsonStringEquals(doc, tok, "boolean"))
		return API_PTYPE_BOOL;
	if (SparkJsonStringEquals(doc, tok, "array"))
		return API_PTYPE_ARR;
	if (SparkJsonStringEquals(doc, tok, "object"))
		return API_PTYPE_OBJ;
	return 0u;
}

static uint32_t api_prop_type_mask(const SparkJsonDocument *doc, int32_t prop_obj)
{
	int32_t t = SparkJsonFindObjectMember(doc, prop_obj, "type");
	uint32_t mask = 0u;
	uint32_t n;
	uint32_t i;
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
	char *tmp = 0;
	uint32_t len = 0u;
	if (tok < 0 || api_json_copy_bytes_arena(doc, tok, &tmp, &len) != SPARK_STATUS_OK)
		return 0;
	if (len >= cap)
		len = (uint32_t)(cap - 1u);
	memcpy(dst, tmp, len);
	dst[len] = '\0';
	api_ptr_free(tmp);
	return 1;
}

static void api_extract_func_props_alloc(
	const SparkJsonDocument *doc, int32_t props_obj, ApiToolFuncSpec *fn)
{
	int32_t key_tok = doc->tokens[props_obj].child_count >= 2u ? props_obj + 1 : -1;
	while (key_tok >= 0 && fn->param_count < API_MAX_TOOL_PARAMS) {
		int32_t val_tok = key_tok + 1;
		if (val_tok >= (int32_t)doc->token_count)
			break;
		if (SparkJsonTokenIsType(doc, val_tok, SPARK_JSON_TOKEN_OBJECT)) {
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
	int32_t fn_obj;
	int32_t nm;
	int32_t params;
	int32_t props;
	ApiToolFuncSpec *dst;
	if (schema->func_count >= API_MAX_TOOLS || !SparkJsonTokenIsType(doc, item, SPARK_JSON_TOKEN_OBJECT))
		return;
	fn_obj = SparkJsonFindObjectMember(doc, item, "function");
	if (fn_obj < 0 || !SparkJsonTokenIsType(doc, fn_obj, SPARK_JSON_TOKEN_OBJECT))
		fn_obj = item;
	nm = SparkJsonFindObjectMember(doc, fn_obj, "name");
	dst = &schema->funcs[schema->func_count];
	if (!api_copy_ident_trunc_alloc(doc, nm, dst->name, sizeof(dst->name)))
		return;
	params = SparkJsonFindObjectMember(doc, fn_obj, "parameters");
	props = (params >= 0 && SparkJsonTokenIsType(doc, params, SPARK_JSON_TOKEN_OBJECT))
		? SparkJsonFindObjectMember(doc, params, "properties") : -1;
	if (props >= 0 && SparkJsonTokenIsType(doc, props, SPARK_JSON_TOKEN_OBJECT))
		api_extract_func_props_alloc(doc, props, dst);
	schema->func_count++;
}

static uint32_t api_doc_has_hist_calls(const SparkJsonDocument *doc, int32_t root)
{
	int32_t msgs = SparkJsonFindObjectMember(doc, root, "messages");
	uint32_t count;
	uint32_t i;
	if (msgs < 0 || !SparkJsonTokenIsType(doc, msgs, SPARK_JSON_TOKEN_ARRAY))
		return 0u;
	count = SparkJsonGetArrayElementCount(doc, msgs);
	for (i = 0u; i < count; i++) {
		int32_t m = SparkJsonGetArrayElement(doc, msgs, i);
		if (m >= 0 && SparkJsonTokenIsType(doc, m, SPARK_JSON_TOKEN_OBJECT) &&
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
	uint32_t n;
	uint32_t i;
	if (choice_none != 0u || (has_tools == 0u && has_hist == 0u))
		return 0;
	schema = (ApiToolSchema *)api_arena_calloc(1u, sizeof(*schema));
	if (schema == 0)
		return 0;
	schema->parse_enabled = 1u;
	n = has_tools != 0u ? SparkJsonGetArrayElementCount(doc, tools_tok) : 0u;
	for (i = 0u; i < n; i++)
		api_extract_one_tool_alloc(doc, SparkJsonGetArrayElement(doc, tools_tok, i), schema);
	return schema;
}

static const ApiToolFuncSpec *api_find_tool_func(const ApiToolSchema *schema, const char *name)
{
	uint32_t i;
	if (schema == 0 || name == 0)
		return 0;
	for (i = 0u; i < schema->func_count; i++) {
		if (strcmp(schema->funcs[i].name, name) == 0)
			return &schema->funcs[i];
	}
	return 0;
}

static uint32_t api_lookup_param_mask(
	const ApiToolSchema *schema, const char *func_name, const char *param_name)
{
	const ApiToolFuncSpec *fn = api_find_tool_func(schema, func_name);
	uint32_t i;
	if (fn == 0 || param_name == 0)
		return 0u;
	for (i = 0u; i < fn->param_count; i++) {
		if (strcmp(fn->params[i].name, param_name) == 0)
			return fn->params[i].type_mask;
	}
	return 0u;
}

static int32_t api_is_ws(char c)
{
	return (c == ' ' || c == '\t' || c == '\n' || c == '\r') ? 1 : 0;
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
	if (sl->len >= 2u && sl->ptr[0] == '\r' && sl->ptr[1] == '\n') {
		sl->ptr += 2;
		sl->len -= 2u;
	} else if (sl->len >= 1u && sl->ptr[0] == '\n') {
		sl->ptr++;
		sl->len--;
	}
	if (sl->len >= 2u && sl->ptr[sl->len - 2u] == '\r' && sl->ptr[sl->len - 1u] == '\n')
		sl->len -= 2u;
	else if (sl->len >= 1u && sl->ptr[sl->len - 1u] == '\n')
		sl->len--;
}

static size_t api_scan_digits(const char *s, size_t i, size_t n)
{
	while (i < n && s[i] >= '0' && s[i] <= '9')
		i++;
	return i;
}

static int32_t api_scan_frac_exp(const char *s, size_t n, size_t *pos, uint32_t *has_frac)
{
	size_t i = *pos;
	size_t d_end;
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
	size_t i = 0u;
	size_t d_end;
	uint32_t has_frac = 0u;
	if (n == 0u || n > 64u)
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
	return (int_only == 0u || has_frac == 0u) ? 1 : 0;
}

static int32_t api_valid_json_compound_alloc(const char *s, size_t n, SparkJsonTokenType kind)
{
	SparkJsonDocument doc;
	void *scratch = 0;
	int32_t root;
	int32_t ok = 0;
	if (n < 2u)
		return 0;
	if (api_json_parse_arena(s, n, &doc, &scratch) == SPARK_STATUS_OK) {
		root = SparkJsonGetRootToken(&doc);
		ok = (root >= 0 && SparkJsonTokenIsType(&doc, root, kind)) ? 1 : 0;
	}
	api_arena_release(scratch);
	return ok;
}

static int32_t api_try_compound_val_alloc(ApiDynBuf *out, uint32_t mask, ApiSlice tr)
{
	int32_t want_arr = ((mask & API_PTYPE_ARR) != 0u ||
		(mask == 0u && tr.len >= 2u && tr.ptr[0] == '[')) ? 1 : 0;
	int32_t want_obj = ((mask & API_PTYPE_OBJ) != 0u ||
		(mask == 0u && tr.len >= 2u && tr.ptr[0] == '{')) ? 1 : 0;
	if (want_arr != 0 && api_valid_json_compound_alloc(tr.ptr, tr.len, SPARK_JSON_TOKEN_ARRAY))
		return api_dyn_push_bytes(out, tr.ptr, tr.len);
	if (want_obj != 0 && api_valid_json_compound_alloc(tr.ptr, tr.len, SPARK_JSON_TOKEN_OBJECT))
		return api_dyn_push_bytes(out, tr.ptr, tr.len);
	return -1;
}

static int32_t api_push_typed_val_alloc(ApiDynBuf *out, uint32_t mask, ApiSlice raw)
{
	ApiSlice tr = raw;
	int32_t cmp;
	api_trim_slice(&tr);
	if ((mask & API_PTYPE_BOOL) != 0u) {
		if (tr.len == 4u && strncasecmp(tr.ptr, "true", 4u) == 0)
			return api_dyn_push_cstr(out, "true");
		if (tr.len == 5u && strncasecmp(tr.ptr, "false", 5u) == 0)
			return api_dyn_push_cstr(out, "false");
	}
	if ((mask & API_PTYPE_INT) != 0u && api_valid_json_number(tr.ptr, tr.len, 1u))
		return api_dyn_push_bytes(out, tr.ptr, tr.len);
	if ((mask & API_PTYPE_NUM) != 0u && api_valid_json_number(tr.ptr, tr.len, 0u))
		return api_dyn_push_bytes(out, tr.ptr, tr.len);
	cmp = api_try_compound_val_alloc(out, mask, tr);
	if (cmp >= 0)
		return cmp;
	return api_dyn_push_cstr(out, "\"") &&
		api_dyn_push_escaped(out, raw.ptr, raw.len) &&
		api_dyn_push_cstr(out, "\"");
}

static const char *api_mem_find(const char *hay, size_t hay_len, const char *needle)
{
	size_t nlen = strlen(needle);
	size_t i;
	if (nlen == 0u || hay_len < nlen)
		return 0;
	for (i = 0u; i + nlen <= hay_len; i++) {
		if (hay[i] == needle[0] && memcmp(hay + i, needle, nlen) == 0)
			return hay + i;
	}
	return 0;
}

static int32_t api_matching_quote_pair(ApiSlice sl)
{
	if (sl.len < 2u)
		return 0;
	if (sl.ptr[0] == '"' && sl.ptr[sl.len - 1u] == '"')
		return 1;
	return (sl.ptr[0] == '\'' && sl.ptr[sl.len - 1u] == '\'') ? 1 : 0;
}

static char *api_normalize_func_name_alloc(const ApiToolSchema *schema, ApiSlice sl)
{
	size_t pn = sizeof("call ") - 1u;
	api_trim_slice(&sl);
	if (api_matching_quote_pair(sl)) {
		sl.ptr++;
		sl.len -= 2u;
	}
	if (sl.len > pn && strncmp(sl.ptr, "call ", pn) == 0) {
		char *cand = api_slice_dup_alloc(sl.ptr + pn, sl.len - pn);
		int32_t known = (schema == 0 || schema->func_count == 0u ||
			api_find_tool_func(schema, cand) != 0) ? 1 : 0;
		if (cand != 0 && known != 0)
			return cand;
		api_ptr_free(cand);
	}
	return sl.len != 0u ? api_slice_dup_alloc(sl.ptr, sl.len) : 0;
}

static int32_t api_push_kv_pair_alloc(ApiParamBuildCtx *ctx, ApiSlice key, ApiSlice val)
{
	char *kdup;
	uint32_t mask;
	int32_t ok;
	api_trim_slice(&key);
	if (key.len == 0u)
		return 0;
	kdup = api_slice_dup_alloc(key.ptr, key.len);
	if (kdup == 0)
		return 0;
	mask = api_lookup_param_mask(ctx->schema, ctx->fname, kdup);
	ok = (ctx->count == 0u || api_dyn_push_cstr(&ctx->args, ",")) &&
		api_dyn_push_cstr(&ctx->args, "\"") &&
		api_dyn_push_escaped(&ctx->args, key.ptr, key.len) &&
		api_dyn_push_cstr(&ctx->args, "\":") &&
		api_push_typed_val_alloc(&ctx->args, mask, val);
	api_ptr_free(kdup);
	if (ok != 0)
		ctx->count++;
	return ok;
}

static int32_t api_parse_xml_params_alloc(
	const ApiToolSchema *schema, const char *fname, ApiSlice body, char **json_out)
{
	ApiParamBuildCtx ctx = {{0, 0u, 0u}, 0u, schema, fname};
	size_t pos = 0u;
	if (!api_dyn_push_cstr(&ctx.args, "{"))
		return 0;
	while (pos < body.len) {
		const char *ps = api_mem_find(body.ptr + pos, body.len - pos, "<parameter=");
		const char *gt;
		const char *pe;
		ApiSlice key;
		ApiSlice val;
		if (ps == 0)
			break;
		gt = (const char *)memchr(ps + 11, '>', (size_t)(body.ptr + body.len - (ps + 11)));
		pe = gt != 0 ? api_mem_find(gt + 1, (size_t)(body.ptr + body.len - (gt + 1)), "</parameter>") : 0;
		if (gt == 0 || pe == 0) {
			api_dyn_buf_free(&ctx.args);
			return 0;
		}
		key = (ApiSlice){ps + 11, (size_t)(gt - (ps + 11))};
		val = (ApiSlice){gt + 1, (size_t)(pe - (gt + 1))};
		api_strip_param_newlines(&val);
		if (!api_push_kv_pair_alloc(&ctx, key, val)) {
			api_dyn_buf_free(&ctx.args);
			return 0;
		}
		pos = (size_t)((pe + 12) - body.ptr);
	}
	if (!api_dyn_push_cstr(&ctx.args, "}")) {
		api_dyn_buf_free(&ctx.args);
		return 0;
	}
	*json_out = ctx.args.bytes;
	return 1;
}

static int32_t api_record_call_alloc(ApiParsedTools *pt, char *name, char *args_json)
{
	if (name == 0 || args_json == 0 || pt->call_count >= API_MAX_PARSED_CALLS) {
		api_ptr_free(name);
		api_ptr_free(args_json);
		return 0;
	}
	pt->calls[pt->call_count].name = name;
	pt->calls[pt->call_count].args_json = args_json;
	pt->call_count++;
	return 1;
}

static int32_t api_parse_func_block_alloc(
	const ApiToolSchema *schema, ApiSlice blk, ApiParsedTools *pt)
{
	size_t pos = 0u;
	int32_t added = 0;
	while (pos < blk.len) {
		const char *fs = api_mem_find(blk.ptr + pos, blk.len - pos, "<function=");
		const char *gt;
		const char *fe;
		char *fname;
		char *args = 0;
		if (fs == 0)
			break;
		gt = (const char *)memchr(fs + 10, '>', (size_t)(blk.ptr + blk.len - (fs + 10)));
		fe = gt != 0 ? api_mem_find(gt + 1, (size_t)(blk.ptr + blk.len - (gt + 1)), "</function>") : 0;
		if (gt == 0 || fe == 0)
			break;
		fname = api_normalize_func_name_alloc(schema, (ApiSlice){fs + 10, (size_t)(gt - (fs + 10))});
		if (fname != 0 && api_parse_xml_params_alloc(
			schema, fname, (ApiSlice){gt + 1, (size_t)(fe - (gt + 1))}, &args))
			added += api_record_call_alloc(pt, fname, args);
		else
			api_ptr_free(fname);
		pos = (size_t)((fe + 11) - blk.ptr);
	}
	return added > 0 ? 1 : 0;
}

static char *api_extract_json_args_alloc(const SparkJsonDocument *doc, int32_t fn_obj)
{
	int32_t args = SparkJsonFindObjectMember(doc, fn_obj, "arguments");
	char *args_str = 0;
	uint32_t alen = 0u;
	if (args < 0)
		args = SparkJsonFindObjectMember(doc, fn_obj, "parameters");
	if (args >= 0 && SparkJsonTokenIsType(doc, args, SPARK_JSON_TOKEN_STRING))
		(void)api_json_copy_bytes_arena(doc, args, &args_str, &alen);
	else if (args >= 0 && SparkJsonTokenIsType(doc, args, SPARK_JSON_TOKEN_OBJECT))
		(void)api_json_copy_raw_arena(doc, args, &args_str, &alen);
	else
		args_str = api_slice_dup_alloc("{}", 2u);
	return args_str;
}

static char *api_extract_json_fname(
	const ApiToolSchema *schema, const SparkJsonDocument *doc, int32_t fn_obj)
{
	int32_t nm = SparkJsonFindObjectMember(doc, fn_obj, "name");
	char *raw_name = 0;
	uint32_t nlen = 0u;
	char *fname = 0;
	if (nm >= 0 && api_json_copy_bytes_arena(doc, nm, &raw_name, &nlen) == SPARK_STATUS_OK)
		fname = api_normalize_func_name_alloc(schema, (ApiSlice){raw_name, nlen});
	api_ptr_free(raw_name);
	return fname;
}

static int32_t api_parse_json_call_alloc(
	const ApiToolSchema *schema, ApiSlice blk, ApiParsedTools *pt)
{
	SparkJsonDocument doc;
	void *scratch = 0;
	int32_t root;
	int32_t fn_obj;
	char *fname = 0;
	char *args_str = 0;
	api_trim_slice(&blk);
	if (blk.len < 2u || blk.ptr[0] != '{')
		return 0;
	if (api_json_parse_arena(blk.ptr, blk.len, &doc, &scratch) != SPARK_STATUS_OK)
		return 0;
	root = SparkJsonGetRootToken(&doc);
	fn_obj = SparkJsonFindObjectMember(&doc, root, "function");
	if (!SparkJsonTokenIsType(&doc, fn_obj, SPARK_JSON_TOKEN_OBJECT))
		fn_obj = root;
	if (fn_obj >= 0) {
		fname = api_extract_json_fname(schema, &doc, fn_obj);
		args_str = api_extract_json_args_alloc(&doc, fn_obj);
	}
	api_arena_release(scratch);
	return api_record_call_alloc(pt, fname, args_str);
}

static int32_t api_extract_quoted_name(ApiSlice tag, ApiSlice *out)
{
	const char *nm = api_mem_find(tag.ptr, tag.len, "name=");
	char q;
	const char *end;
	if (nm == 0 || (size_t)(nm + 6 - tag.ptr) > tag.len)
		return 0;
	nm += 5;
	q = *nm;
	if (q != '"' && q != '\'')
		return 0;
	nm++;
	end = (const char *)memchr(nm, q, (size_t)(tag.ptr + tag.len - nm));
	if (end == 0)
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
		if (h == 0)
			return 0;
		p = h + pl;
		while ((size_t)(p - s.ptr) < s.len && *p == ' ')
			p++;
		if ((size_t)(s.ptr + s.len - p) >= kl && memcmp(p, kw, kl) == 0) {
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
	if (p == 0) {
		p = api_mem_find(s.ptr, s.len, xml_end);
		if (p != 0)
			*after = p + strlen(xml_end);
	}
	return p;
}

static int32_t api_parse_dsml_params_alloc(
	const ApiToolSchema *schema, const char *fname, ApiSlice body, char **json_out)
{
	ApiParamBuildCtx ctx = {{0, 0u, 0u}, 0u, schema, fname};
	size_t pos = 0u;
	if (!api_dyn_push_cstr(&ctx.args, "{"))
		return 0;
	while (pos < body.len) {
		const char *pa = 0;
		const char *ea = 0;
		const char *ps = api_find_dsml_tag((ApiSlice){body.ptr + pos, body.len - pos},
			API_DSML_OPEN, "parameter", &pa);
		const char *gt;
		const char *pe;
		ApiSlice key = {0, 0u};
		ApiSlice val;
		if (ps == 0)
			break;
		gt = (const char *)memchr(pa, '>', (size_t)(body.ptr + body.len - pa));
		pe = gt != 0 ? api_find_dsml_close((ApiSlice){gt + 1, (size_t)(body.ptr + body.len - (gt + 1))},
			"parameter>", "</parameter>", &ea) : 0;
		if (gt == 0 || pe == 0 ||
			!api_extract_quoted_name((ApiSlice){pa, (size_t)(gt - pa)}, &key)) {
			api_dyn_buf_free(&ctx.args);
			return 0;
		}
		val = (ApiSlice){gt + 1, (size_t)(pe - (gt + 1))};
		api_strip_param_newlines(&val);
		if (!api_push_kv_pair_alloc(&ctx, key, val)) {
			api_dyn_buf_free(&ctx.args);
			return 0;
		}
		pos = (size_t)(ea - body.ptr);
	}
	if (!api_dyn_push_cstr(&ctx.args, "}")) {
		api_dyn_buf_free(&ctx.args);
		return 0;
	}
	*json_out = ctx.args.bytes;
	return 1;
}

static void api_parse_one_dsml_alloc(
	const ApiToolSchema *schema, ApiSlice tag, ApiSlice body, ApiParsedTools *pt)
{
	ApiSlice nm = {0, 0u};
	char *fname;
	char *args = 0;
	if (!api_extract_quoted_name(tag, &nm))
		return;
	fname = api_normalize_func_name_alloc(schema, nm);
	if (fname != 0 && api_parse_dsml_params_alloc(schema, fname, body, &args))
		(void)api_record_call_alloc(pt, fname, args);
	else
		api_ptr_free(fname);
}

static int32_t api_parse_dsml_calls_alloc(
	const ApiToolSchema *schema, ApiSlice text, ApiParsedTools *pt, size_t *first_off)
{
	size_t pos = 0u;
	const char *ba = 0;
	const char *blk = api_find_dsml_tag(text, API_DSML_OPEN, "function_calls>", &ba);
	if (blk == 0)
		blk = api_find_dsml_tag(text, API_DSML_OPEN, "calls>", &ba);
	while (pos < text.len) {
		const char *ia = 0;
		const char *ea = 0;
		const char *is = api_find_dsml_tag((ApiSlice){text.ptr + pos, text.len - pos},
			API_DSML_OPEN, "invoke", &ia);
		const char *gt;
		const char *ie;
		if (is == 0)
			break;
		if (pt->call_count == 0u)
			*first_off = (blk != 0 && blk < is) ? (size_t)(blk - text.ptr) : (size_t)(is - text.ptr);
		gt = (const char *)memchr(ia, '>', (size_t)(text.ptr + text.len - ia));
		ie = gt != 0 ? api_find_dsml_close((ApiSlice){gt + 1, (size_t)(text.ptr + text.len - (gt + 1))},
			"invoke>", "</invoke>", &ea) : 0;
		if (gt == 0 || ie == 0)
			break;
		api_parse_one_dsml_alloc(schema, (ApiSlice){ia, (size_t)(gt - ia)},
			(ApiSlice){gt + 1, (size_t)(ie - (gt + 1))}, pt);
		pos = (size_t)(ea - text.ptr);
	}
	return pt->call_count > 0u ? 1 : 0;
}

static void api_parsed_tools_free(ApiParsedTools *pt)
{
	uint32_t i;
	for (i = 0u; i < pt->call_count; i++) {
		api_arena_release(pt->calls[i].name);
		api_arena_release(pt->calls[i].args_json);
	}
	memset(pt, 0, sizeof(*pt));
}

static uint32_t api_trimmed_prefix_len(const char *text, size_t first_off)
{
	size_t n = first_off;
	size_t i = 0u;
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
		if (ts == 0)
			break;
		te = api_mem_find(ts + 11, (size_t)(text.ptr + text.len - (ts + 11)), "</tool_call>");
		if (te == 0)
			break;
		if (pt->call_count == 0u)
			*first_off = (size_t)(ts - text.ptr);
		inner = (ApiSlice){ts + 11, (size_t)(te - (ts + 11))};
		if (!api_parse_func_block_alloc(schema, inner, pt))
			(void)api_parse_json_call_alloc(schema, inner, pt);
		pos = (size_t)((te + 12) - text.ptr);
	}
}

static int32_t api_tool_parse_alloc(
	const ApiToolSchema *schema, const char *text, uint32_t text_bytes, ApiParsedTools *pt)
{
	size_t first_off = text_bytes;
	const char *fs;
	memset(pt, 0, sizeof(*pt));
	if (text == 0 || text_bytes == 0u)
		return 0;
	api_scan_tagged_calls_alloc(schema, (ApiSlice){text, text_bytes}, pt, &first_off);
	fs = pt->call_count == 0u ? api_mem_find(text, text_bytes, "<function=") : 0;
	if (fs != 0) {
		first_off = (size_t)(fs - text);
		(void)api_parse_func_block_alloc(schema, (ApiSlice){fs, text_bytes - first_off}, pt);
	}
	if (pt->call_count == 0u)
		(void)api_parse_dsml_calls_alloc(schema, (ApiSlice){text, text_bytes}, pt, &first_off);
	if (pt->call_count > 0u)
		pt->prefix_bytes = api_trimmed_prefix_len(text, first_off);
	return pt->call_count > 0u ? 1 : 0;
}

static int32_t api_append_one_tool_call(
	ApiDynBuf *out, uint64_t req_id, uint32_t idx, const ApiParsedCall *c, int32_t with_index)
{
	char hdr[96];
	if (with_index == 0 && idx != 0u && !api_dyn_push_cstr(out, ","))
		return 0;
	if (with_index != 0)
		(void)snprintf(hdr, sizeof(hdr),
			"{\"index\":%u,\"id\":\"call_%" PRIu64 "_%u\",\"type\":\"function\","
			"\"function\":{\"name\":\"", idx, req_id, idx);
	else
		(void)snprintf(hdr, sizeof(hdr),
			"{\"id\":\"call_%" PRIu64 "_%u\",\"type\":\"function\","
			"\"function\":{\"name\":\"", req_id, idx);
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
	if (ok != 0 && pt->prefix_bytes == 0u)
		ok = api_dyn_push_cstr(&out, "null");
	else if (ok != 0)
		ok = api_dyn_push_cstr(&out, "\"") &&
			api_dyn_push_escaped(&out, text, pt->prefix_bytes) &&
			api_dyn_push_cstr(&out, "\"");
	ok = ok != 0 && api_dyn_push_cstr(&out, ",\"tool_calls\":[");
	for (i = 0u; ok != 0 && i < pt->call_count; i++)
		ok = api_append_one_tool_call(&out, req_id, i, &pt->calls[i], 0);
	ok = ok != 0 && api_dyn_push_cstr(&out, "]}");
	if (ok == 0) {
		api_dyn_buf_free(&out);
		return 0;
	}
	*msg_out = out.bytes;
	return 1;
}

#include "model_api_tool_sse.h"

#endif
