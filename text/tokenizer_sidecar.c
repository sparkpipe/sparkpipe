#include "sparkpipe/spark_tokenizer_sidecar.h"
#include "sparkpipe/spark_error_site.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define SPARK_TOKENIZER_SIDECAR_DETECT_BYTES 8u
#define SPARK_TOKENIZER_SIDECAR_PAIR_BITS 1024u
#define SPARK_TOKENIZER_SIDECAR_PAIR_WORDS (SPARK_TOKENIZER_SIDECAR_PAIR_BITS / 64u)

typedef struct SparkTokenizerSpecialFilter {
	uint64_t first_mask[4];
	uint64_t single_mask[4];
	uint64_t pair_bloom[SPARK_TOKENIZER_SIDECAR_PAIR_WORDS];
	uint32_t match_special;
	uint32_t active_count;
} SparkTokenizerSpecialFilter;

typedef struct SidecarMatch {
	uint32_t token_id;
	uint32_t matched_bytes;
	uint32_t strip_left;
} SidecarMatch;

typedef struct SidecarEncCtx {
	const SparkTokenizer *fast_tok;
	const char *text;
	uint32_t text_bytes;
	uint32_t encode_flags;
	uint32_t seg_flags;
	SparkTokenizerWorkspace *ws;
	SparkTokenizerEncoding *enc;
} SidecarEncCtx;

static uint32_t look_like_compiled_magic(const uint8_t *bytes) {
	uint64_t magic = 0u;
	uint32_t index;
	for ( index = 0u; index < SPARK_TOKENIZER_SIDECAR_DETECT_BYTES; ++index )
		magic |= (uint64_t)bytes[index] << (8u * index);
	return magic == SPARK_TOKENIZER_COMPILED_FILE_MAGIC ? 1u : 0u;
}

void SparkTokenizerSidecarReset(SparkTokenizerSidecar *sidecar) {
	if ( sidecar == 0 ) return;
	memset(sidecar, 0, sizeof(*sidecar));
	sidecar->abi_version = SPARK_TOKENIZER_SIDECAR_ABI_VERSION;
	sidecar->descriptor_bytes = SPARK_TOKENIZER_SIDECAR_DESCRIPTOR_BYTES;
}

void SparkTokenizerSidecarUnload(SparkTokenizerSidecar *sidecar) {
	if ( sidecar == 0 ) return;
	SparkTokenizerDestroy(&sidecar->tokenizer);
	SparkTokenizerSidecarReset(sidecar);
}

static SparkStatus SparkTokenizerSidecarDetectFormat(const char *asset_path, uint32_t *format_out) {
	FILE *file = fopen(asset_path, "rb");
	uint8_t prefix[SPARK_TOKENIZER_SIDECAR_DETECT_BYTES];
	size_t read_bytes;
	if ( file == 0 ) SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	read_bytes = fread(prefix, 1u, sizeof(prefix), file);
	fclose(file);
	if ( read_bytes == 0u ) SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	if ( prefix[0] == (uint8_t)'{' ) *format_out = SPARK_TOKENIZER_SIDECAR_FORMAT_HUGGINGFACE_JSON;
	else if ( read_bytes >= sizeof(prefix) && look_like_compiled_magic(prefix) != 0u )
		*format_out = SPARK_TOKENIZER_SIDECAR_FORMAT_COMPILED;
	else *format_out = SPARK_TOKENIZER_SIDECAR_FORMAT_TIKTOKEN_RANKS;
	return SPARK_STATUS_OK;
}

static SparkStatus sidecar_load_by_format(
	SparkTokenizerSidecar *sidecar, const SparkTokenizerSidecarConfiguration *cfg) {
	if ( cfg->format == SPARK_TOKENIZER_SIDECAR_FORMAT_HUGGINGFACE_JSON ) {
		SparkTokenizerHuggingFaceJsonConfiguration c = { .abi_version = SPARK_TOKENIZER_ABI_VERSION,
			.descriptor_bytes = SPARK_TOKENIZER_HF_JSON_CONFIGURATION_DESCRIPTOR_BYTES,
			.tokenizer_json_path = cfg->asset_path };
		return SparkTokenizerLoadHuggingFaceJson(&sidecar->tokenizer, &c);
	}
	if ( cfg->format == SPARK_TOKENIZER_SIDECAR_FORMAT_TIKTOKEN_RANKS ) {
		SparkTokenizerTiktokenRanksConfiguration c = { .abi_version = SPARK_TOKENIZER_ABI_VERSION,
			.descriptor_bytes = SPARK_TOKENIZER_TIKTOKEN_RANKS_CONFIGURATION_DESCRIPTOR_BYTES,
			.ranks_path = cfg->asset_path };
		return SparkTokenizerLoadTiktokenRanks(&sidecar->tokenizer, &c);
	}
	if ( cfg->format == SPARK_TOKENIZER_SIDECAR_FORMAT_COMPILED ) {
		SparkTokenizerCompiledFileConfiguration c = { .abi_version = SPARK_TOKENIZER_ABI_VERSION,
			.descriptor_bytes = SPARK_TOKENIZER_COMPILED_FILE_CONFIGURATION_DESCRIPTOR_BYTES,
			.compiled_tokenizer_path = cfg->asset_path };
		return SparkTokenizerLoadCompiledFile(&sidecar->tokenizer, &c);
	}
	SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
}

static uint32_t SidecarMaxTokenBytes(const SparkTokenizer *tok) {
	uint32_t id, max_b = 0u;
	if ( tok->token_text_bytes_by_id != 0 && tok->token_text_by_id != 0 )
		for ( id = 0u; id <= tok->maximum_token_id; ++id )
			if ( tok->token_text_by_id[id] != 0 && tok->token_text_bytes_by_id[id] > max_b )
				max_b = tok->token_text_bytes_by_id[id];
	if ( tok->special_tokens != 0 )
		for ( id = 0u; id < tok->special_token_count; ++id )
			if ( tok->special_tokens[id].text_bytes > max_b )
				max_b = tok->special_tokens[id].text_bytes;
	return max_b;
}

SparkStatus SparkTokenizerSidecarLoad(
	SparkTokenizerSidecar *sidecar, const SparkTokenizerSidecarConfiguration *configuration) {
	SparkTokenizerSidecarConfiguration loaded;
	uint32_t format;
	SparkStatus status;
	if ( sidecar == 0 || configuration == 0 || configuration->asset_path == 0 || configuration->asset_path[0] == '\0' )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ( configuration->abi_version != SPARK_TOKENIZER_SIDECAR_ABI_VERSION ||
		configuration->descriptor_bytes != SPARK_TOKENIZER_SIDECAR_CONFIGURATION_DESCRIPTOR_BYTES ||
		configuration->format > SPARK_TOKENIZER_SIDECAR_FORMAT_COMPILED ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	SparkTokenizerSidecarReset(sidecar);
	format = configuration->format;
	if ( format == SPARK_TOKENIZER_SIDECAR_FORMAT_AUTO ) {
		status = SparkTokenizerSidecarDetectFormat(configuration->asset_path, &format);
		if ( status != SPARK_STATUS_OK ) return status;
	}
	loaded = *configuration;
	loaded.format = format;
	status = sidecar_load_by_format(sidecar, &loaded);
	if ( status != SPARK_STATUS_OK ) {
		SparkTokenizerSidecarReset(sidecar);
		return status;
	}
	sidecar->format = format;
	sidecar->maximum_token_text_bytes = SidecarMaxTokenBytes(&sidecar->tokenizer);
	return SPARK_STATUS_OK;
}

static uint32_t sidecar_is_white_space(uint32_t value) {
	if ( (value >= 0x09u && value <= 0x0Du) || value == 0x20u || value == 0x85u ) return 1u;
	if ( value == 0xA0u || value == 0x1680u || (value >= 0x2000u && value <= 0x200Au) ) return 1u;
	if ( value == 0x2028u || value == 0x2029u || value == 0x202Fu || value == 0x205Fu ) return 1u;
	return value == 0x3000u ? 1u : 0u;
}

static uint32_t SidecarDecodeCp(const char *text, uint32_t start, uint32_t len, uint32_t *cp) {
	uint8_t b0 = (uint8_t)text[start];
	if ( len == 1u && b0 < 0x80u ) {
		*cp = b0;
		return 1u;
	}
	if ( len == 2u && b0 >= 0xC2u && b0 <= 0xDFu ) {
		*cp = (((uint32_t)b0 & 0x1Fu) << 6) | ((uint8_t)text[start + 1u] & 0x3Fu);
		return 1u;
	}
	if ( len == 3u && b0 >= 0xE0u && b0 <= 0xEFu ) {
		uint8_t b1 = (uint8_t)text[start + 1u];
		if ( (b0 == 0xE0u && b1 < 0xA0u) || (b0 == 0xEDu && b1 >= 0xA0u) ) return 0u;
		*cp = (((uint32_t)b0 & 0x0Fu) << 12) | (((uint32_t)b1 & 0x3Fu) << 6) | ((uint8_t)text[start + 2u] & 0x3Fu);
		return 1u;
	}
	return 0u;
}

static uint32_t SparkTokenizerSidecarStripLeft(const char *text, uint32_t floor, uint32_t position) {
	while ( position > floor ) {
		uint32_t start = position - 1u, code_point = 0u;
		while ( start > floor && ((uint8_t)text[start] & 0xC0u) == 0x80u ) start -= 1u;
		if ( !SidecarDecodeCp(text, start, position - start, &code_point) ) break;
		if ( !sidecar_is_white_space(code_point) ) break;
		position = start;
	}
	return position;
}

static void SparkTokenizerSidecarBuildFilter(
	const SparkTokenizer *tokenizer, uint32_t match_special, SparkTokenizerSpecialFilter *filter) {
	uint32_t index;
	memset(filter, 0, sizeof(*filter));
	filter->match_special = match_special;
	for ( index = 0u; index < tokenizer->special_token_count; ++index ) {
		const SparkTokenizerSpecialToken *token = &tokenizer->special_tokens[index];
		uint8_t b0;
		if ( (token->is_special != 0u && match_special == 0u) || token->text == 0 || token->text_bytes == 0u )
			continue;
		filter->active_count += 1u;
		b0 = (uint8_t)token->text[0];
		filter->first_mask[b0 >> 6] |= 1ull << (b0 & 63u);
		if ( token->text_bytes == 1u )
			filter->single_mask[b0 >> 6] |= 1ull << (b0 & 63u);
		else {
			uint32_t slot = ((uint32_t)b0 * 31u + (uint8_t)token->text[1]) & (SPARK_TOKENIZER_SIDECAR_PAIR_BITS - 1u);
			filter->pair_bloom[slot >> 6] |= 1ull << (slot & 63u);
		}
	}
}

static uint32_t SidecarTokenMatches(
	const SparkTokenizerSpecialToken *tok, const char *p, uint32_t rem, uint32_t match_special) {
	if ( tok->is_special != 0u && match_special == 0u ) return 0u;
	if ( tok->text == 0 || tok->text_bytes == 0u || tok->text_bytes > rem ) return 0u;
	if ( (uint8_t)tok->text[0] != (uint8_t)p[0] ) return 0u;
	return memcmp(p, tok->text, tok->text_bytes) == 0 ? 1u : 0u;
}

static uint32_t sidecar_match_special_at(
	const SparkTokenizer *tokenizer, const SparkTokenizerSpecialFilter *filter,
	const char *text, uint32_t text_bytes, SidecarMatch *out) {
	uint8_t b0 = (uint8_t)text[0];
	uint32_t index;
	if ( (filter->first_mask[b0 >> 6] & (1ull << (b0 & 63u))) == 0u ) return 0u;
	if ( (filter->single_mask[b0 >> 6] & (1ull << (b0 & 63u))) == 0u ) {
		uint32_t slot;
		if ( text_bytes <= 1u ) return 0u;
		slot = ((uint32_t)b0 * 31u + (uint8_t)text[1]) & (SPARK_TOKENIZER_SIDECAR_PAIR_BITS - 1u);
		if ( (filter->pair_bloom[slot >> 6] & (1ull << (slot & 63u))) == 0u ) return 0u;
	}
	for ( index = 0u; index < tokenizer->special_token_count; ++index ) {
		const SparkTokenizerSpecialToken *tok = &tokenizer->special_tokens[index];
		if ( SidecarTokenMatches(tok, text, text_bytes, filter->match_special) != 0u ) {
			out->token_id = tok->token_id;
			out->matched_bytes = tok->text_bytes;
			out->strip_left = tok->strip_left;
			return 1u;
		}
	}
	return 0u;
}

static SparkStatus SparkTokenizerSidecarAppendSegment(
	const SidecarEncCtx *ctx, const char *text, uint32_t text_bytes) {
	SparkTokenizerEncoding seg;
	SparkStatus status;
	uint32_t rem;
	if ( text_bytes == 0u ) return SPARK_STATUS_OK;
	SparkTokenizerEncodingReset(&seg);
	rem = ctx->enc->token_count < ctx->enc->token_capacity ? ctx->enc->token_capacity - ctx->enc->token_count : 0u;
	seg.token_capacity = rem;
	seg.token_ids = rem != 0u ? ctx->enc->token_ids + ctx->enc->token_count : 0;
	status = SparkTokenizerEncodeUtf8WithWorkspace(ctx->fast_tok, text, text_bytes, ctx->seg_flags, ctx->ws, &seg);
	if ( status != SPARK_STATUS_OK && status != SPARK_STATUS_CAPACITY_EXCEEDED ) return status;
	ctx->enc->token_count += seg.token_count;
	ctx->enc->overflow_token_count += seg.overflow_token_count;
	ctx->enc->invalid_segment_count += seg.invalid_segment_count;
	return SPARK_STATUS_OK;
}

static uint32_t SidecarCanFastSplit(
	const SparkTokenizerSidecar *sidecar, uint32_t text_bytes, uint32_t encode_flags,
	const SparkTokenizerWorkspace *ws, const SparkTokenizerEncoding *enc) {
	if ( text_bytes == 0u || sidecar->tokenizer.special_token_count == 0u ) return 0u;
	if ( (encode_flags & ~SPARK_TOKENIZER_ENCODE_KNOWN_FLAGS) != 0u ) return 0u;
	if ( ws == 0 || ws->abi_version != SPARK_TOKENIZER_ABI_VERSION ||
		ws->descriptor_bytes != SPARK_TOKENIZER_WORKSPACE_DESCRIPTOR_BYTES ) return 0u;
	if ( enc == 0 || enc->abi_version != SPARK_TOKENIZER_ABI_VERSION ||
		enc->descriptor_bytes != SPARK_TOKENIZER_ENCODING_DESCRIPTOR_BYTES ) return 0u;
	return (enc->token_ids == 0 && enc->token_capacity != 0u) ? 0u : 1u;
}

static SparkStatus SidecarStartSplit(SidecarEncCtx *ctx, SparkTokenizer *fast_tok, uint32_t orig_add_prefix) {
	uint32_t add_prefix = ((ctx->encode_flags & SPARK_TOKENIZER_ENCODE_FLAG_ADD_PREFIX_SPACE) != 0u ||
		orig_add_prefix != 0u) && ctx->text[0] != ' ';
	fast_tok->add_prefix_space = 0u;
	ctx->enc->token_count = 0u;
	ctx->enc->overflow_token_count = 0u;
	ctx->enc->invalid_segment_count = 0u;
	return add_prefix != 0u ? SparkTokenizerSidecarAppendSegment(ctx, " ", 1u) : SPARK_STATUS_OK;
}

static SparkStatus SidecarEmitMatch(
	const SidecarEncCtx *ctx, const SidecarMatch *m, uint32_t seg_start, uint32_t pos) {
	uint32_t seg_end = m->strip_left ? SparkTokenizerSidecarStripLeft(ctx->text, seg_start, pos) : pos;
	SparkStatus status = SparkTokenizerSidecarAppendSegment(ctx, ctx->text + seg_start, seg_end - seg_start);
	if ( status != SPARK_STATUS_OK ) return status;
	if ( ctx->enc->token_count < ctx->enc->token_capacity )
		ctx->enc->token_ids[ctx->enc->token_count++] = m->token_id;
	else
		ctx->enc->overflow_token_count += 1u;
	return SPARK_STATUS_OK;
}

static SparkStatus SidecarScanSpecials(
	const SparkTokenizer *orig_tok, const SparkTokenizerSpecialFilter *filter,
	SidecarEncCtx *ctx, SparkTokenizer *fast_tok, uint32_t *started_out) {
	uint32_t pos = 0u, seg_start = 0u, started = 0u;
	SparkStatus status;
	while ( pos < ctx->text_bytes ) {
		SidecarMatch m = { 0u, 0u, 0u };
		if ( !sidecar_match_special_at(orig_tok, filter, ctx->text + pos, ctx->text_bytes - pos, &m) ) {
			pos += 1u;
			continue;
		}
		if ( started == 0u ) {
			started = 1u;
			status = SidecarStartSplit(ctx, fast_tok, orig_tok->add_prefix_space);
			if ( status != SPARK_STATUS_OK ) return status;
		}
		status = SidecarEmitMatch(ctx, &m, seg_start, pos);
		if ( status != SPARK_STATUS_OK ) return status;
		pos += m.matched_bytes;
		seg_start = pos;
	}
	*started_out = started;
	if ( started == 0u ) return SPARK_STATUS_OK;
	return SparkTokenizerSidecarAppendSegment(ctx, ctx->text + seg_start, ctx->text_bytes - seg_start);
}

SparkStatus SparkTokenizerSidecarEncodeText(
	const SparkTokenizerSidecar *sidecar, const char *text, uint32_t text_bytes,
	uint32_t encode_flags, SparkTokenizerWorkspace *workspace, SparkTokenizerEncoding *encoding) {
	SparkTokenizerSpecialFilter filter;
	SparkTokenizer fast_tok;
	SidecarEncCtx ctx;
	uint32_t started = 0u;
	SparkStatus status;
	if ( sidecar == 0 || sidecar->abi_version != SPARK_TOKENIZER_SIDECAR_ABI_VERSION ||
		sidecar->descriptor_bytes != SPARK_TOKENIZER_SIDECAR_DESCRIPTOR_BYTES ||
		sidecar->format == SPARK_TOKENIZER_SIDECAR_FORMAT_AUTO ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ( text == 0 || !SidecarCanFastSplit(sidecar, text_bytes, encode_flags, workspace, encoding) )
		return SparkTokenizerEncodeUtf8WithWorkspace(&sidecar->tokenizer, text, text_bytes, encode_flags, workspace,
			encoding);
	SparkTokenizerSidecarBuildFilter(&sidecar->tokenizer,
		(encode_flags & SPARK_TOKENIZER_ENCODE_FLAG_DISABLE_SPECIAL_TOKEN_MATCH) == 0u ? 1u : 0u, &filter);
	fast_tok = sidecar->tokenizer;
	fast_tok.special_token_count = 0u;
	if ( filter.active_count == 0u )
		return SparkTokenizerEncodeUtf8WithWorkspace(&fast_tok, text, text_bytes, encode_flags, workspace, encoding);
	ctx = (SidecarEncCtx){ &fast_tok, text, text_bytes, encode_flags,
		encode_flags & ~SPARK_TOKENIZER_ENCODE_FLAG_ADD_PREFIX_SPACE, workspace, encoding };
	status = SidecarScanSpecials(&sidecar->tokenizer, &filter, &ctx, &fast_tok, &started);
	if ( status != SPARK_STATUS_OK ) return status;
	if ( started == 0u )
		return SparkTokenizerEncodeUtf8WithWorkspace(&fast_tok, text, text_bytes, encode_flags, workspace, encoding);
	if ( encoding->overflow_token_count != 0u ) SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	return SPARK_STATUS_OK;
}

static uint32_t SidecarTrimAtStop(
	const uint32_t *token_ids, uint32_t token_count, const uint32_t *stop_ids, uint32_t stop_count) {
	uint32_t i, j;
	if ( stop_count == 0u ) return token_count;
	for ( i = 0u; i < token_count; ++i )
		for ( j = 0u; j < stop_count; ++j )
			if ( stop_ids[j] == token_ids[i] ) return i;
	return token_count;
}

SparkStatus SparkTokenizerSidecarDecodeText(
	const SparkTokenizerSidecar *sidecar, const uint32_t *token_ids, uint32_t token_count,
	const uint32_t *stop_token_ids, uint32_t stop_token_count, uint32_t decode_flags,
	char *text, uint32_t text_capacity, uint32_t *text_bytes_out) {
	uint32_t effective_count;
	if ( text_bytes_out != 0 ) *text_bytes_out = 0u;
	if ( sidecar == 0 || sidecar->abi_version != SPARK_TOKENIZER_SIDECAR_ABI_VERSION ||
		sidecar->descriptor_bytes != SPARK_TOKENIZER_SIDECAR_DESCRIPTOR_BYTES ||
		sidecar->format == SPARK_TOKENIZER_SIDECAR_FORMAT_AUTO ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ( (token_count != 0u && token_ids == 0) || (stop_token_count != 0u && stop_token_ids == 0) )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	effective_count = SidecarTrimAtStop(token_ids, token_count, stop_token_ids, stop_token_count);
	return SparkTokenizerDecodeTokenIds(&sidecar->tokenizer, token_ids, effective_count,
		decode_flags, text, text_capacity, text_bytes_out);
}
