#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>

#define SP_PACK_ARENA_MAGIC 0x53504152u
#define SP_PACK_ARENA_DEFAULT_CAP (32ull << 30)

typedef struct SpPackArenaHdr {
	size_t prev_used;
	size_t prev_hdr_off;
	uint32_t live;
	uint32_t magic;
} SpPackArenaHdr;

typedef struct SpPackArena {
	uint8_t *base;
	size_t cap;
	size_t used;
	size_t last_hdr_off;
} SpPackArena;

typedef struct SpPackCliCommon {
	const char *source_dir;
	const char *out_dir;
	const char *pack_name;
	const char *dtype;
	uint32_t tp;
	int32_t rank;
} SpPackCliCommon;

static inline bool sp_pack_arena_init(SpPackArena *ar, size_t cap_bytes)
{
	if (ar == 0) {
		return false;
	}
	const size_t cap = (cap_bytes == 0u) ? (size_t)SP_PACK_ARENA_DEFAULT_CAP : cap_bytes;
	int32_t flags = MAP_PRIVATE | MAP_ANONYMOUS;
#ifdef MAP_NORESERVE
	flags |= MAP_NORESERVE;
#endif
	void *buf = mmap(0, cap, PROT_READ | PROT_WRITE, flags, -1, 0);
	if (buf == MAP_FAILED) {
		return false;
	}
	*ar = (SpPackArena){ (uint8_t *)buf, cap, 0u, SIZE_MAX };
	return true;
}

static inline void sp_pack_arena_destroy(SpPackArena *ar)
{
	if (ar != 0 && ar->base != 0 && ar->cap > 0u) {
		(void)munmap(ar->base, ar->cap);
	}
	if (ar != 0) {
		*ar = (SpPackArena){ 0, 0u, 0u, SIZE_MAX };
	}
}

static inline void sp_pack_arena_reset(SpPackArena *ar)
{
	if (ar != 0) {
		ar->used = 0u;
		ar->last_hdr_off = SIZE_MAX;
	}
}

static inline void *sp_pack_arena_take(SpPackArena *ar, size_t bytes, bool zero_fill)
{
	if (ar == 0 || bytes == 0u) {
		return 0;
	}
	if (ar->base == 0 && !sp_pack_arena_init(ar, 0u)) {
		return 0;
	}
	const size_t hdr_off = (ar->used + 63u) & ~(size_t)63u;
	if (hdr_off > ar->cap || 64u > ar->cap - hdr_off) {
		return 0;
	}
	const size_t data_off = hdr_off + 64u;
	if (bytes > ar->cap - data_off) {
		return 0;
	}
	SpPackArenaHdr *hdr = (SpPackArenaHdr *)(void *)(ar->base + hdr_off);
	*hdr = (SpPackArenaHdr){ ar->used, ar->last_hdr_off, 1u, SP_PACK_ARENA_MAGIC };
	ar->last_hdr_off = hdr_off;
	ar->used = data_off + bytes;
	if (zero_fill) {
		memset(ar->base + data_off, 0, bytes);
	}
	return ar->base + data_off;
}

static inline void sp_pack_arena_put(SpPackArena *ar, void *ptr)
{
	if (ar == 0 || ptr == 0 || ar->base == 0) {
		return;
	}
	const uintptr_t base_u = (uintptr_t)ar->base;
	const uintptr_t ptr_u = (uintptr_t)ptr;
	if (ptr_u < base_u + 64u || ptr_u - base_u > ar->used) {
		return;
	}
	SpPackArenaHdr *hdr = (SpPackArenaHdr *)(void *)((uint8_t *)ptr - 64u);
	if (hdr->magic != SP_PACK_ARENA_MAGIC) {
		return;
	}
	hdr->live = 0u;
	while (ar->last_hdr_off != SIZE_MAX) {
		SpPackArenaHdr *top = (SpPackArenaHdr *)(void *)(ar->base + ar->last_hdr_off);
		if (top->live != 0u) {
			break;
		}
		ar->used = top->prev_used;
		ar->last_hdr_off = top->prev_hdr_off;
	}
}

static inline void sp_writer_destroy(SpRankWriter *w)
{
	if (w != 0) {
		free(w->entries);
		w->entries = 0;
	}
}

static inline void sp_heap_str_destroy(char *s)
{
	free(s);
}

static inline bool sp_pack_tp_ok(uint32_t tp)
{
	return tp >= 1u && tp <= 64u && (tp & (tp - 1u)) == 0u;
}

static inline bool sp_pack_apply_flag(const char *flag, const char *val, SpPackCliCommon *c)
{
	if (strcmp(flag, "--source") == 0) {
		c->source_dir = val;
		return true;
	}
	if (strcmp(flag, "--out") == 0) {
		c->out_dir = val;
		return true;
	}
	if (strcmp(flag, "--name") == 0) {
		c->pack_name = val;
		return true;
	}
	if (c->dtype != 0 && strcmp(flag, "--dtype") == 0) {
		c->dtype = val;
		return true;
	}
	if (strcmp(flag, "--tp") == 0) {
		return SpParseArgU32(val, &c->tp);
	}
	if (strcmp(flag, "--rank") == 0) {
		return SpParseRankArg(val, &c->rank);
	}
	return false;
}

static inline bool sp_pack_parse_cli(int32_t argc, char **argv, const char *cmd,
	const char *def_name, SpPackCliCommon *c)
{
	const char *dt = c->dtype;
	*c = (SpPackCliCommon){ 0, 0, def_name, dt, 16u, -1 };
	for (int32_t i = 0; i < argc; i += 2) {
		if (i + 1 >= argc || !sp_pack_apply_flag(argv[i], argv[i + 1], c)) {
			fprintf(stderr, "sparkpipe_pack %s: unexpected argument %s\n", cmd, argv[i]);
			return false;
		}
	}
	const bool name_ok = c->pack_name == 0 || SpIsSafeName(c->pack_name);
	const bool req_ok = c->source_dir != 0 && c->out_dir != 0 && name_ok;
	if (!req_ok || !sp_pack_tp_ok(c->tp) || c->rank >= (int32_t)c->tp) {
		fprintf(stderr, "usage: sparkpipe_pack %s --source <dir> --out <dir> "
			"[--tp 1|2|4|8|16|32|64] [--rank R] [--name <prefix>]\n", cmd);
		return false;
	}
	return true;
}

static inline bool sp_pack_load_cfg_json(const char *source_dir,
	SparkJsonDocument *doc, int32_t *out_root, int32_t *out_tc)
{
	char path[SP_PATH_CAP];
	const int32_t np = snprintf(path, sizeof(path), "%s/config.json", source_dir);
	SparkJsonDocumentReset(doc);
	if (np <= 0 || (size_t)np >= sizeof(path)) {
		return false;
	}
	if (SparkJsonLoadFile(path, doc) != SPARK_STATUS_OK) {
		return false;
	}
	const int32_t root = SparkJsonGetRootToken(doc);
	const int32_t tc = SparkJsonFindObjectMember(doc, root, "text_config");
	*out_root = root;
	if (out_tc != 0) {
		*out_tc = tc >= 0 ? tc : root;
	}
	return true;
}

static inline bool sp_writer_open_sp(SpRankWriter *w, const char *out_dir,
	const char *stem, uint32_t tp, uint32_t rank)
{
	memset(w, 0, sizeof(*w));
	w->rank = rank & 0xFFFFu;
	const char *fmt = (rank & 0x10000u) != 0u
		? "%s/%s.tp%u.rank%02u.sp" : "%s/%s.tp%u.rank%u.sp";
	const int32_t nf = snprintf(w->final_path, sizeof(w->final_path),
		fmt, out_dir, stem, tp, w->rank);
	const int32_t np = snprintf(w->payload_path, sizeof(w->payload_path),
		"%s.payload", w->final_path);
	const bool ok_f = nf > 0 && (size_t)nf < sizeof(w->final_path);
	const bool ok_p = np > 0 && (size_t)np < sizeof(w->payload_path);
	if (!ok_f || !ok_p) {
		return false;
	}
	w->payload_fp = fopen(w->payload_path, "wb");
	return w->payload_fp != 0;
}

static inline bool sp_writer_close_sp(SpRankWriter *w, bool ok,
	const char *cfg_json, SpCodec codec, const char *ctag)
{
	if (ok) {
		ok = SpWriterFinalizeWithConfig(w, cfg_json, codec);
	} else {
		SpWriterCleanupPayload(w);
	}
	if (ok && ctag != 0) {
		printf("WROTE %s tensors=%zu codec=%s\n", w->final_path, w->entry_count, ctag);
	}
	sp_writer_destroy(w);
	return ok;
}

typedef struct SpPackCliArgs {
    const char *source_dir;
    const char *out_dir;
    const char *pack_name;
    uint32_t tp;
    int32_t only_rank;
} SpPackCliArgs;

static inline bool sp_pack_parse_cli_args(int32_t argc, char **argv,
    const char *cmd, const char *def_name, SpPackCliArgs *out)
{
    SpPackCliCommon c = { 0 };
    if (!sp_pack_parse_cli(argc, argv, cmd, def_name, &c)) {
        return false;
    }
    *out = (SpPackCliArgs){ c.source_dir, c.out_dir, c.pack_name, c.tp, c.rank };
    return true;
}
