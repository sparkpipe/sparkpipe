#pragma once

#include "sparkpipe_pack_core.h"

typedef struct SpChunkSpec {
	const char *name;
	const char *kind;
	const uint32_t *shape;
	uint32_t shape_count;
	const void *const *chunks;
	const size_t *sizes;
	size_t chunk_count;
	bool has_global_scale;
	float global_scale;
} SpChunkSpec;

static bool SpWriterAppendChunksC(SpRankWriter *w, const SpChunkSpec *s)
{
	uint8_t zeros[SPARK_NAMED_PACK_ALIGNMENT];
	uint64_t total = 0u;
	if (w->skip)
		return true;
	const bool bad_meta = strlen(s->name) >= SPARK_NAMED_PACK_MAX_NAME_BYTES ||
		strlen(s->kind) >= SPARK_NAMED_PACK_MAX_KIND_BYTES ||
		s->shape_count > SPARK_NAMED_PACK_MAX_SHAPE;
	if (bad_meta) {
		fprintf(stderr, "sparkpipe_pack: tensor metadata exceeds SPNP limits for %s\n", s->name);
		return false;
	}
	const uint64_t pad = (SPARK_NAMED_PACK_ALIGNMENT -
		(w->payload_offset % SPARK_NAMED_PACK_ALIGNMENT)) % SPARK_NAMED_PACK_ALIGNMENT;
	if (pad > 0u) {
		memset(zeros, 0, sizeof(zeros));
		if (fwrite(zeros, 1u, (size_t)pad, w->payload_fp) != (size_t)pad)
			return false;
		w->payload_offset += pad;
	}
	for (size_t i = 0u; i < s->chunk_count; ++i) {
		if (s->sizes[i] > 0u && fwrite(s->chunks[i], 1u, s->sizes[i], w->payload_fp) != s->sizes[i])
			return false;
		total += (uint64_t)s->sizes[i];
	}
	SpOutTensor *g = (SpOutTensor *)sp_vec_grow_alloc(
		w->entries, w->entry_count, &w->entry_cap, sizeof(*g), 64u);
	if (g == 0)
		return false;
	w->entries = g;
	SpOutTensor *e = &w->entries[w->entry_count++];
	memset(e, 0, sizeof(*e));
	(void)SparkCopyString(e->name, (uint32_t)sizeof(e->name), s->name);
	(void)SparkCopyString(e->kind, (uint32_t)sizeof(e->kind), s->kind);
	e->offset = w->payload_offset;
	e->payload_size = total;
	e->shape_count = s->shape_count;
	e->has_global_scale = s->has_global_scale;
	e->global_scale = s->global_scale;
	if (s->shape_count > 0u)
		memcpy(e->shape, s->shape, s->shape_count * sizeof(uint32_t));
	w->payload_offset += total;
	return true;
}

#define SpWriterAppendChunks(w, nm, kd, sh, sc, ch, sz, cc) \
	SpWriterAppendChunksC((w), &(SpChunkSpec){ (nm), (kd), (sh), (sc), (ch), (sz), (cc), false, 0.0f })

static bool SpWriterAppendEntryC(SpRankWriter *w, const SpChunkSpec *s)
{
	return SpWriterAppendChunksC(w, s);
}

#define SpWriterAppendEntry(w, nm, kd, sh, sc, dt, dsz, hgs, gs) \
	SpWriterAppendEntryC((w), &(SpChunkSpec){ \
		(nm), (kd), (sh), (sc), &(const void *){ (dt) }, &(const size_t){ (dsz) }, \
		(dsz) > 0u ? 1u : 0u, (hgs), (gs) })

static char *sp_str_buf_alloc(char *buf, size_t need, size_t *cap)
{
	if (need <= *cap)
		return buf;
	size_t nc = *cap == 0u ? 4096u : *cap * 2u;
	while (nc < need)
		nc *= 2u;
	char *g = (char *)realloc(buf, nc);
	if (g != 0)
		*cap = nc;
	return g;
}

static bool SpAppendStr(char **buf, size_t *len, size_t *cap, const char *text)
{
	const size_t add = strlen(text);
	char *g = sp_str_buf_alloc(*buf, *len + add + 1u, cap);
	if (g == 0)
		return false;
	*buf = g;
	memcpy(*buf + *len, text, add + 1u);
	*len += add;
	return true;
}

static void SpWriterCleanupPayload(SpRankWriter *w)
{
	if (w->payload_fp != 0) {
		(void)fclose(w->payload_fp);
		w->payload_fp = 0;
	}
	if (w->payload_path[0] != '\0')
		(void)unlink(w->payload_path);
}

static bool SpEscapeName(const char *name, char *dst, size_t cap)
{
	size_t len = 0u;
	if (!SparkJsonAppendEscaped(dst, cap, &len, name, strlen(name)) || len >= cap)
		return false;
	dst[len] = '\0';
	return true;
}

static bool SpWriterAppendTensorJson(const SpOutTensor *e, size_t idx,
	char **json, size_t *jlen, size_t *jcap)
{
	char esc[SPARK_NAMED_PACK_MAX_NAME_BYTES * 2u], tmp[512];
	if (!SpEscapeName(e->name, esc, sizeof(esc)))
		return false;
	if (!SpAppendStr(json, jlen, jcap, idx == 0u ? "\"" : ",\"") ||
		!SpAppendStr(json, jlen, jcap, esc))
		return false;
	snprintf(tmp, sizeof(tmp), "\":{\"offset\":%" PRIu64 ",\"bytes\":%" PRIu64
		",\"align\":%u,\"kind\":\"%s\",\"shape\":[",
		e->offset, e->payload_size, SPARK_NAMED_PACK_ALIGNMENT, e->kind);
	if (!SpAppendStr(json, jlen, jcap, tmp))
		return false;
	for (uint32_t d = 0u; d < e->shape_count; ++d) {
		snprintf(tmp, sizeof(tmp), "%s%u", d == 0u ? "" : ",", e->shape[d]);
		if (!SpAppendStr(json, jlen, jcap, tmp))
			return false;
	}
	if (e->has_global_scale)
		snprintf(tmp, sizeof(tmp), "],\"global_scale\":%.9g}", (double)e->global_scale);
	else
		snprintf(tmp, sizeof(tmp), "]}");
	return SpAppendStr(json, jlen, jcap, tmp);
}

static char *SpWriterBuildJson(const SpRankWriter *w, const char *cfg_json,
	const char *codec_name, size_t *out_len)
{
	char *json = 0, tmp[512];
	size_t jlen = 0u, jcap = 0u;
	snprintf(tmp, sizeof(tmp),
		"{\"format\":{\"magic\":%u,\"version\":%u,\"alignment\":%u,\"codec\":\"%s\"},\"config\":",
		SPARK_NAMED_PACK_MAGIC, SPARK_NAMED_PACK_VERSION, SPARK_NAMED_PACK_ALIGNMENT, codec_name);
	bool ok = SpAppendStr(&json, &jlen, &jcap, tmp) &&
		SpAppendStr(&json, &jlen, &jcap, cfg_json) &&
		SpAppendStr(&json, &jlen, &jcap, ",\"tensors\":{");
	for (size_t i = 0u; ok && i < w->entry_count; ++i)
		ok = SpWriterAppendTensorJson(&w->entries[i], i, &json, &jlen, &jcap);
	ok = ok && SpAppendStr(&json, &jlen, &jcap, "}}");
	if (!ok) {
		sp_heap_str_destroy(json);
		return 0;
	}
	*out_len = jlen;
	return json;
}

static bool SpWriterStreamPack(const SpRankWriter *w, const char *json, size_t jlen)
{
	uint8_t hdr[SP_PACK_HDR_SIZE], pad_zeros[SPARK_NAMED_PACK_ALIGNMENT], chunk[65536];
	FILE *out_fp = fopen(w->final_path, "wb");
	if (out_fp == 0)
		return false;
	SpWriteU32Le(hdr, SPARK_NAMED_PACK_MAGIC);
	SpWriteU32Le(hdr + sizeof(uint32_t), SPARK_NAMED_PACK_VERSION);
	SpWriteU64Le(hdr + sizeof(uint64_t), (uint64_t)jlen);
	const uint64_t pad = (SPARK_NAMED_PACK_ALIGNMENT -
		(((uint64_t)sizeof(hdr) + jlen) % SPARK_NAMED_PACK_ALIGNMENT)) % SPARK_NAMED_PACK_ALIGNMENT;
	memset(pad_zeros, 0, sizeof(pad_zeros));
	bool ok = fwrite(hdr, 1u, sizeof(hdr), out_fp) == sizeof(hdr) &&
		fwrite(json, 1u, jlen, out_fp) == jlen &&
		(pad == 0u || fwrite(pad_zeros, 1u, (size_t)pad, out_fp) == (size_t)pad);
	FILE *in_fp = ok ? fopen(w->payload_path, "rb") : 0;
	ok = ok && in_fp != 0;
	while (ok) {
		const size_t got = fread(chunk, 1u, sizeof(chunk), in_fp);
		if (got > 0u && fwrite(chunk, 1u, got, out_fp) != got)
			ok = false;
		if (got < sizeof(chunk)) {
			ok = ok && ferror(in_fp) == 0;
			break;
		}
	}
	if (in_fp != 0)
		(void)fclose(in_fp);
	ok = ok && fflush(out_fp) == 0 && fsync(fileno(out_fp)) == 0;
	if (fclose(out_fp) != 0)
		ok = false;
	return ok;
}

static bool SpWriterWriteSidecars(const char *final_path)
{
	char sha_hex[SPARK_SHA256_HEX_BYTES];
	char sidecar[SP_PATH_CAP + 128u], line[SP_PATH_CAP + 128u];
	uint8_t hdr[SP_PACK_HDR_SIZE];
	if (SparkSha256File(final_path, sha_hex) != SPARK_STATUS_OK)
		return false;
	const char *base = strrchr(final_path, '/');
	base = base != 0 ? base + 1 : final_path;
	snprintf(sidecar, sizeof(sidecar), "%s.sha256", final_path);
	snprintf(line, sizeof(line), "%s  %s\n", sha_hex, base);
	if (SparkWriteEntireFile(sidecar, line, strlen(line)) != SPARK_STATUS_OK)
		return false;
	memset(hdr, 0, sizeof(hdr));
	SpWriteU32Le(hdr, 0x58504557u);
	SpWriteU32Le(hdr + sizeof(uint32_t), 2u);
	snprintf(sidecar, sizeof(sidecar), "%s.experts", final_path);
	return SparkWriteEntireFile(sidecar, hdr, sizeof(hdr)) == SPARK_STATUS_OK;
}

static bool SpWriterFinalizeRaw(SpRankWriter *w, const char *config_obj_json, const char *codec_name)
{
	if (fflush(w->payload_fp) != 0) {
		SpWriterCleanupPayload(w);
		return false;
	}
	const bool closed_ok = fclose(w->payload_fp) == 0;
	w->payload_fp = 0;
	if (!closed_ok) {
		(void)unlink(w->payload_path);
		return false;
	}
	size_t jlen = 0u;
	char *json = SpWriterBuildJson(w, config_obj_json, codec_name, &jlen);
	const bool ok = json != 0 && SpWriterStreamPack(w, json, jlen);
	sp_heap_str_destroy(json);
	(void)unlink(w->payload_path);
	return ok && SpWriterWriteSidecars(w->final_path);
}

static bool SpWriterFinalizeWithConfig(SpRankWriter *w, const char *config_json, SpCodec codec)
{
	return SpWriterFinalizeRaw(w, config_json, SpCodecName(codec));
}

static bool SpWriterFinalizeJson(SpRankWriter *w, const char *config_fields, const char *codec_name)
{
	char *wrapped = 0;
	size_t wlen = 0u, wcap = 0u;
	bool ok = SpAppendStr(&wrapped, &wlen, &wcap, "{") &&
		SpAppendStr(&wrapped, &wlen, &wcap, config_fields) &&
		SpAppendStr(&wrapped, &wlen, &wcap, "}");
	if (ok)
		ok = SpWriterFinalizeRaw(w, wrapped, codec_name);
	else
		SpWriterCleanupPayload(w);
	sp_heap_str_destroy(wrapped);
	return ok;
}

static bool SpWriterFinalize(SpRankWriter *w, const SpContract *c, uint32_t tp, SpCodec codec)
{
	char cfg[512];
	if (c->is_step5) {
		snprintf(cfg, sizeof(cfg),
			"{\"tp_degree\":%u,\"tp_rank\":%u,\"rank\":%u,\"hidden\":%u,\"hidden_dimension\":%u,"
			"\"layers\":%u,\"layer_count\":%u,\"vocab\":%u,\"vocabulary_size\":%u,\"experts\":%u,"
			"\"top_k\":%u,\"intermediate\":%u,\"moe_intermediate\":%u,\"mtp_layers\":%u}",
			tp, w->rank, w->rank, c->hidden_dimension, c->hidden_dimension,
			c->layer_count, c->layer_count, c->vocabulary_size, c->vocabulary_size,
			c->experts, c->top_k, c->intermediate, c->moe_intermediate, c->mtp_layers);
	} else {
		snprintf(cfg, sizeof(cfg),
			"{\"tp_degree\":%u,\"rank\":%u,\"hidden_dimension\":%u,\"layer_count\":%u,\"vocabulary_size\":%u}",
			tp, w->rank, c->hidden_dimension, c->layer_count, c->vocabulary_size);
	}
	return SpWriterFinalizeWithConfig(w, cfg, codec);
}

static void SpInspectEmitEntry(const SpCheckpoint *ckpt, size_t idx, bool json_mode)
{
	const SpTensorMeta *tm = &ckpt->tensors[idx];
	const uint64_t bytes = tm->data_end - tm->data_begin;
	if (json_mode) {
		char esc[SP_NAME_CAP * 2u];
		if (!SpEscapeName(tm->name, esc, sizeof(esc)))
			esc[0] = '\0';
		printf("%s{\"name\":\"%s\",\"dtype\":\"%s\",\"shard\":\"%s\",\"bytes\":%" PRIu64 ",\"shape\":[",
			idx == 0u ? "" : ",", esc, SpSrcDtypeName(tm->dtype),
			ckpt->shards[tm->shard_index].name, bytes);
		for (uint32_t d = 0u; d < tm->ndim; ++d)
			printf("%s%" PRIu64, d == 0u ? "" : ",", tm->shape[d]);
		printf("]}");
		return;
	}
	printf("  %-52s %-8s [", tm->name, SpSrcDtypeName(tm->dtype));
	for (uint32_t d = 0u; d < tm->ndim; ++d)
		printf("%s%" PRIu64, d == 0u ? "" : ",", tm->shape[d]);
	printf("] bytes=%" PRIu64 " shard=%s\n", bytes, ckpt->shards[tm->shard_index].name);
}

static int32_t SpCmdInspect(int32_t argc, char **argv)
{
	const char *dir_path = 0;
	bool json_mode = false;
	for (int32_t i = 0; i < argc; ++i) {
		if (strcmp(argv[i], "--json") == 0)
			json_mode = true;
		else if (dir_path == 0)
			dir_path = argv[i];
		else {
			fprintf(stderr, "sparkpipe_pack inspect: unexpected argument %s\n", argv[i]);
			return 2;
		}
	}
	if (dir_path == 0) {
		fprintf(stderr, "usage: sparkpipe_pack inspect <safetensors_dir> [--json]\n");
		return 2;
	}
	SpCheckpoint ckpt;
	if (!SpCheckpointLoad(dir_path, &ckpt))
		return 1;
	uint64_t total_payload = 0u;
	for (size_t idx = 0u; idx < ckpt.tensor_count; ++idx)
		total_payload += ckpt.tensors[idx].data_end - ckpt.tensors[idx].data_begin;
	printf(json_mode ? "{\"shards\":%zu,\"tensors\":%zu,\"payload_bytes\":%" PRIu64 ",\"entries\":["
		: "shards=%zu tensors=%zu payload_bytes=%" PRIu64 "\n",
		ckpt.shard_count, ckpt.tensor_count, total_payload);
	for (size_t idx = 0u; idx < ckpt.tensor_count; ++idx)
		SpInspectEmitEntry(&ckpt, idx, json_mode);
	if (json_mode)
		printf("]}\n");
	sp_checkpoint_destroy(&ckpt);
	return 0;
}

static bool SpVerifySidecarSha(const char *pack_path, const char computed_hex[SPARK_SHA256_HEX_BYTES])
{
	char sidecar_path[SP_PATH_CAP], *text = 0;
	size_t text_len = 0u;
	const size_t hex_len = SPARK_SHA256_HEX_BYTES - 1u;
	const int32_t n = snprintf(sidecar_path, sizeof(sidecar_path), "%s.sha256", pack_path);
	if (n <= 0 || (size_t)n >= sizeof(sidecar_path))
		return false;
	if (!SparkPathExists(sidecar_path))
		return true;
	if (SparkReadEntireFile(sidecar_path, &text, &text_len) != SPARK_STATUS_OK) {
		fprintf(stderr, "sparkpipe_pack verify: failed to read %s\n", sidecar_path);
		return false;
	}
	const bool ok = text_len >= hex_len && memcmp(text, computed_hex, hex_len) == 0;
	if (!ok)
		fprintf(stderr, "sparkpipe_pack verify: sha256 mismatch against %s\n", sidecar_path);
	sp_heap_str_destroy(text);
	return ok;
}

static bool SpVerifyPackSpans(SparkNamedPack *pack, size_t *out_count)
{
	const SparkJsonDocument *doc = SparkNamedPackDocument(pack);
	const int32_t root = doc != 0 ? SparkJsonGetRootToken(doc) : -1;
	const int32_t ttok = doc != 0 ? SparkJsonFindObjectMember(doc, root, "tensors") : -1;
	if (ttok < 0 || !SparkJsonTokenIsType(doc, ttok, SPARK_JSON_TOKEN_OBJECT))
		return false;
	const size_t max_spans = (size_t)doc->token_count / 2u + 1u;
	SpSpan *spans = (SpSpan *)sp_pack_arena_take(&g_sp_core_ar, max_spans * sizeof(*spans), false);
	if (spans == 0)
		return false;
	size_t cnt = 0u;
	bool ok = true;
	for (int32_t kt = SpNextChildToken(doc, ttok, ttok); ok && kt >= 0; ) {
		const int32_t vt = SpNextChildToken(doc, ttok, kt);
		char tname[SPARK_NAMED_PACK_MAX_NAME_BYTES];
		SparkNamedPackEntry entry;
		ok = vt >= 0 && SpJsonStr(doc, kt, tname, (uint32_t)sizeof(tname)) &&
			SparkNamedPackEntryLoad(pack, tname, &entry) == SPARK_STATUS_OK &&
			(entry.payload_offset % SPARK_NAMED_PACK_ALIGNMENT) == 0u && cnt < max_spans;
		if (ok) {
			spans[cnt++] = (SpSpan){ entry.payload_offset, entry.payload_offset + entry.bytes };
			kt = SpNextChildToken(doc, ttok, vt);
		}
	}
	if (ok && cnt > 1u) {
		qsort(spans, cnt, sizeof(*spans), SpCmpSpan);
		for (size_t s = 1u; ok && s < cnt; ++s)
			ok = spans[s].begin >= spans[s - 1u].end;
	}
	sp_pack_arena_put(&g_sp_core_ar, spans);
	*out_count = cnt;
	return ok;
}

static bool SpVerifyPackContract(SparkNamedPack *pack, const char *contract_path)
{
	if (contract_path == 0)
		return true;
	SpContract c;
	if (!SpContractLoad(contract_path, &c))
		return false;
	const struct {
		const char *k;
		uint32_t want;
	} checks[3] = {
		{ "hidden_dimension", c.hidden_dimension },
		{ "layer_count", c.layer_count },
		{ "vocabulary_size", c.vocabulary_size },
	};
	bool ok = true;
	for (uint32_t i = 0u; ok && i < 3u; ++i) {
		uint32_t got = 0u;
		if (checks[i].want != 0u && SparkNamedPackConfigU32(pack, checks[i].k, &got) == SPARK_STATUS_OK &&
			got != checks[i].want) {
			fprintf(stderr, "sparkpipe_pack verify: %s mismatch (%u vs contract %u)\n",
				checks[i].k, got, checks[i].want);
			ok = false;
		}
	}
	sp_contract_destroy(&c);
	return ok;
}

static int32_t SpCmdVerify(int32_t argc, char **argv)
{
	const char *pack_path = 0, *contract_path = 0;
	for (int32_t i = 0; i < argc; ++i) {
		if (strcmp(argv[i], "--contract") == 0 && i + 1 < argc)
			contract_path = argv[++i];
		else if (pack_path == 0)
			pack_path = argv[i];
		else
			return 2;
	}
	if (pack_path == 0) {
		fprintf(stderr, "usage: sparkpipe_pack verify <stagepack> [--contract <json>]\n");
		return 2;
	}
	SparkNamedPack pack;
	if (SparkNamedPackOpen(pack_path, SPARK_NAMED_PACK_MAGIC, SPARK_NAMED_PACK_VERSION,
		SPARK_NAMED_PACK_ALIGNMENT, &pack) != SPARK_STATUS_OK)
		return 1;
	size_t span_count = 0u;
	uint32_t cfg_tp = 0u;
	const bool ok = SpVerifyPackSpans(&pack, &span_count) && SpVerifyPackContract(&pack, contract_path);
	(void)SparkNamedPackConfigU32(&pack, "tp_degree", &cfg_tp);
	SparkNamedPackClose(&pack);
	char sha_hex[SPARK_SHA256_HEX_BYTES];
	if (!ok || SparkSha256File(pack_path, sha_hex) != SPARK_STATUS_OK || !SpVerifySidecarSha(pack_path, sha_hex))
		return 1;
	printf("PASS %s tensors=%zu tp=%u bytes=%" PRIu64 " sha256=%s\n",
		pack_path, span_count, cfg_tp, (uint64_t)pack.file_bytes, sha_hex);
	return 0;
}
