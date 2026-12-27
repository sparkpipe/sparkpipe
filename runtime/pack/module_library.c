#include "sparkpipe/spark_module_library.h"
#include "sparkpipe/spark_error_site.h"

#include <stddef.h>
#include <stdio.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include "spark_filesystem.h"
#include "sparkpipe/spark_json.h"
#include "sparkpipe/spark_module_abi.h"

#define SPARK_STATIC_ARCHIVE_MAGIC "!<arch>\n"
#define SPARK_THIN_ARCHIVE_MAGIC "!<thin>\n"
#define SPARK_ARCHIVE_MAGIC_BYTES ((uint32_t)(sizeof(SPARK_STATIC_ARCHIVE_MAGIC) - 1u))

static const char kHashSep[] = "\n";

typedef struct ModFieldSpec {
    const char *key;
    uint16_t offset;
    uint16_t cap;
    bool allow_empty;
    uint8_t field_tag;
} ModFieldSpec;

typedef struct SparkModuleLoadCtx {
    SparkJsonDocument doc;
    SparkModuleArtifact *art;
    char *err_buf;
    uint32_t err_cap;
    int32_t root;
    SparkJsonToken toks[SPARK_MODULE_JSON_MAX_TOKENS];
    char raw[SPARK_MODULE_RECORD_MAX_BYTES];
} SparkModuleLoadCtx;

typedef struct SparkPublishCtx {
    const SparkModulePublishRequest *req;
    SparkModulePublishReport *rep;
    char *err_buf;
    uint32_t err_cap;
    const char *ext;
    size_t rec_len;
    char id_key[SPARK_SHA256_HEX_BYTES];
    char val_key[SPARK_SHA256_HEX_BYTES];
    char rel_unit[SPARK_MODULE_PATH_BYTES];
    char rec_buf[SPARK_MODULE_RECORD_MAX_BYTES];
} SparkPublishCtx;

static void mod_err_clear(char *buf, uint32_t cap)
{
    if (buf != 0 && cap != 0u)
        buf[0] = '\0';
}

static const char *mod_or_empty(const char *s)
{
    return s != 0 ? s : "";
}

static bool mod_fmt_fits(int32_t n, size_t cap)
{
    return n >= 0 && (size_t)n < cap;
}

const char *SparkModuleLinkKindStr(SparkModuleLinkUnitKind kind)
{
    if (kind == SPARK_MODULE_LINK_UNIT_RELOCATABLE_OBJECT)
        return "relocatable_object";
    if (kind == SPARK_MODULE_LINK_UNIT_STATIC_ARCHIVE)
        return "static_archive";
    return "invalid";
}

static SparkStatus mod_parse_link_kind(const char *s, SparkModuleLinkUnitKind *out)
{
    if (s == 0 || out == 0)
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    if (strcmp(s, "relocatable_object") == 0) {
        *out = SPARK_MODULE_LINK_UNIT_RELOCATABLE_OBJECT;
        return SPARK_STATUS_OK;
    }
    if (strcmp(s, "static_archive") == 0) {
        *out = SPARK_MODULE_LINK_UNIT_STATIC_ARCHIVE;
        return SPARK_STATUS_OK;
    }
    SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
}

static const char *mod_link_ext(SparkModuleLinkUnitKind kind)
{
    if (kind == SPARK_MODULE_LINK_UNIT_STATIC_ARCHIVE)
        return "a";
    return kind == SPARK_MODULE_LINK_UNIT_RELOCATABLE_OBJECT ? "o" : 0;
}

static SparkStatus mod_detect_link_kind(
    const char *path, SparkModuleLinkUnitKind *out, char *err_buf, uint32_t err_cap)
{
    uint8_t magic[SPARK_ARCHIVE_MAGIC_BYTES];
    if (path == 0 || out == 0)
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    FILE *fp = fopen(path, "rb");
    if (fp == 0) {
        SparkSetError(err_buf, err_cap, "cannot open module link unit '%s'", path);
        SPARK_FAIL(SPARK_STATUS_IO_ERROR);
    }
    memset(magic, 0, sizeof(magic));
    size_t n = fread(magic, 1u, sizeof(magic), fp);
    if (ferror(fp) != 0) {
        (void)fclose(fp);
        SparkSetError(err_buf, err_cap, "cannot read module link unit '%s'", path);
        SPARK_FAIL(SPARK_STATUS_IO_ERROR);
    }
    if ((int32_t)fclose(fp) != 0) {
        SparkSetError(err_buf, err_cap, "cannot close module link unit '%s'", path);
        SPARK_FAIL(SPARK_STATUS_IO_ERROR);
    }
    if (n == sizeof(magic) && memcmp(magic, SPARK_THIN_ARCHIVE_MAGIC, sizeof(magic)) == 0) {
        SparkSetError(
            err_buf, err_cap, "thin archive '%s' is not self-contained and cannot be published", path);
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    *out = (n == sizeof(magic) && memcmp(magic, SPARK_STATIC_ARCHIVE_MAGIC, sizeof(magic)) == 0)
        ? SPARK_MODULE_LINK_UNIT_STATIC_ARCHIVE
        : SPARK_MODULE_LINK_UNIT_RELOCATABLE_OBJECT;
    return SPARK_STATUS_OK;
}

void SparkModuleArtifactReset(SparkModuleArtifact *artifact)
{
    if (artifact != 0)
        memset(artifact, 0, sizeof(*artifact));
}

static bool mod_symbols_valid(
    const char *init_s, const char *exec_s, const char *adm_s, const char *snap_s, const char *dst_s)
{
    if (!SparkCIdentifierIsValid(mod_or_empty(init_s), true) || !SparkCIdentifierIsValid(exec_s, false))
        return false;
    return SparkCIdentifierIsValid(mod_or_empty(adm_s), true) &&
           SparkCIdentifierIsValid(mod_or_empty(snap_s), true) &&
           SparkCIdentifierIsValid(mod_or_empty(dst_s), true);
}

static SparkStatus mod_read_file_buf(const char *path, char *buf, size_t cap, size_t *out_len)
{
    FILE *fp = fopen(path, "rb");
    if (fp == 0)
        SPARK_FAIL(SPARK_STATUS_IO_ERROR);
    size_t n = fread(buf, 1u, cap, fp);
    bool bad = ferror(fp) != 0;
    if ((int32_t)fclose(fp) != 0 || bad)
        SPARK_FAIL(SPARK_STATUS_IO_ERROR);
    if (n >= cap)
        SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
    buf[n] = '\0';
    *out_len = n;
    return SPARK_STATUS_OK;
}

static SparkStatus mod_decode_member(SparkModuleLoadCtx *lc, const ModFieldSpec *sp)
{
    int32_t tok = SparkJsonFindObjectMember(&lc->doc, lc->root, sp->key);
    if (tok < 0 || !SparkJsonTokenIsType(&lc->doc, tok, SPARK_JSON_TOKEN_STRING)) {
        SparkSetError(lc->err_buf, lc->err_cap, "module record field '%s' is missing", sp->key);
        SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
    }
    char *dst = (char *)lc->art + sp->offset;
    uint32_t nbytes = 0u;
    SparkStatus st = SparkJsonDecodeToBuffer(&lc->doc, tok, dst, sp->cap, &nbytes);
    if (st == SPARK_STATUS_CAPACITY_EXCEEDED) {
        SparkSetError(lc->err_buf, lc->err_cap, "module record field '%s' is too long", sp->key);
        return st;
    }
    if (st != SPARK_STATUS_OK)
        return st;
    if (strlen(dst) != (size_t)nbytes)
        SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
    if (!sp->allow_empty && dst[0] == '\0') {
        SparkSetError(lc->err_buf, lc->err_cap, "module record field '%s' is empty", sp->key);
        SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
    }
    return SPARK_STATUS_OK;
}

static SparkStatus mod_load_versions(SparkModuleLoadCtx *lc)
{
    int32_t tok = SparkJsonFindObjectMember(&lc->doc, lc->root, "schema_version");
    if (tok < 0 || SparkJsonGetUInt32(&lc->doc, tok, &lc->art->schema_version) != SPARK_STATUS_OK ||
        lc->art->schema_version != SPARK_MODULE_ARTIFACT_SCHEMA_VERSION) {
        SparkSetError(lc->err_buf, lc->err_cap, "unsupported module record schema_version");
        SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
    }
    tok = SparkJsonFindObjectMember(&lc->doc, lc->root, "module_abi_version");
    if (tok < 0 || SparkJsonGetUInt32(&lc->doc, tok, &lc->art->module_abi_version) != SPARK_STATUS_OK ||
        lc->art->module_abi_version == 0u) {
        SparkSetError(lc->err_buf, lc->err_cap, "module record has invalid module_abi_version");
        SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
    }
    tok = SparkJsonFindObjectMember(&lc->doc, lc->root, "link_unit_kind");
    if (tok < 0 || !SparkJsonTokenIsType(&lc->doc, tok, SPARK_JSON_TOKEN_STRING)) {
        SparkSetError(lc->err_buf, lc->err_cap, "module record link_unit_kind is missing");
        SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
    }
    char kbuf[128];
    uint32_t klen = 0u;
    if (SparkJsonDecodeToBuffer(&lc->doc, tok, kbuf, sizeof(kbuf), &klen) == SPARK_STATUS_OK &&
        strlen(kbuf) == (size_t)klen &&
        mod_parse_link_kind(kbuf, &lc->art->link_unit_kind) == SPARK_STATUS_OK)
        return SPARK_STATUS_OK;
    SparkSetError(lc->err_buf, lc->err_cap, "module record has invalid link_unit_kind");
    SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
}

static SparkStatus mod_load_strings(SparkModuleLoadCtx *lc)
{
    static const ModFieldSpec specs[] = {
        {"module_id", offsetof(SparkModuleArtifact, module_id), SPARK_MODULE_ID_BYTES, false, 1u},
        {"target", offsetof(SparkModuleArtifact, target), SPARK_MODULE_TARGET_BYTES, false, 2u},
        {"artifact_sha256", offsetof(SparkModuleArtifact, artifact_sha256), SPARK_SHA256_HEX_BYTES, false, 3u},
        {"link_unit", offsetof(SparkModuleArtifact, link_unit_path), SPARK_MODULE_PATH_BYTES, false, 4u},
        {"validation_recipe", offsetof(SparkModuleArtifact, validation_recipe), SPARK_MODULE_RECIPE_BYTES, false, 5u},
        {"validator_sha256", offsetof(SparkModuleArtifact, validator_sha256), SPARK_SHA256_HEX_BYTES, false, 6u},
        {"initialize_symbol", offsetof(SparkModuleArtifact, initialize_symbol), SPARK_MODULE_SYMBOL_BYTES, true, 7u},
        {"execute_symbol", offsetof(SparkModuleArtifact, execute_symbol), SPARK_MODULE_SYMBOL_BYTES, false, 8u},
        {"admit_symbol", offsetof(SparkModuleArtifact, admit_symbol), SPARK_MODULE_SYMBOL_BYTES, true, 9u},
        {"snapshot_symbol", offsetof(SparkModuleArtifact, snapshot_symbol), SPARK_MODULE_SYMBOL_BYTES, true, 10u},
        {"destroy_symbol", offsetof(SparkModuleArtifact, destroy_symbol), SPARK_MODULE_SYMBOL_BYTES, true, 11u},
    };
    for (uint32_t i = 0u; i < 11u; ++i) {
        SparkStatus st = mod_decode_member(lc, &specs[i]);
        if (st != SPARK_STATUS_OK)
            return st;
    }
    return SPARK_STATUS_OK;
}

static SparkStatus mod_load_validation(SparkModuleLoadCtx *lc)
{
    SparkModuleArtifact *art = lc->art;
    int32_t tok = SparkJsonFindObjectMember(&lc->doc, lc->root, "validation_state");
    char sbuf[64];
    uint32_t slen = 0u;
    if (tok < 0 || !SparkJsonTokenIsType(&lc->doc, tok, SPARK_JSON_TOKEN_STRING)) {
        SparkSetError(lc->err_buf, lc->err_cap, "module record validation_state is missing");
        SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
    }
    SparkStatus st = SparkJsonDecodeToBuffer(&lc->doc, tok, sbuf, sizeof(sbuf), &slen);
    art->validated = (st == SPARK_STATUS_OK && strlen(sbuf) == (size_t)slen && strcmp(sbuf, "passed") == 0);
    if (!art->validated) {
        SparkSetError(lc->err_buf, lc->err_cap, "module record is not validated");
        SPARK_FAIL(SPARK_STATUS_MODULE_NOT_VALIDATED);
    }
    if (!SparkSha256HexIsValid(art->artifact_sha256) || !SparkSha256HexIsValid(art->validator_sha256)) {
        SparkSetError(lc->err_buf, lc->err_cap, "module record artifact or validator hash is invalid");
        SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
    }
    if (!mod_symbols_valid(art->initialize_symbol, art->execute_symbol,
            art->admit_symbol, art->snapshot_symbol, art->destroy_symbol)) {
        SparkSetError(lc->err_buf, lc->err_cap, "module record contains an invalid C symbol");
        SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
    }
    return SPARK_STATUS_OK;
}

SparkStatus SparkLoadModuleArtifactRecord(
    const char *record_path, SparkModuleArtifact *artifact, char *error_buffer, uint32_t error_buffer_bytes)
{
    SparkModuleLoadCtx lc;
    size_t nbytes = 0u;
    if (record_path == 0 || artifact == 0)
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    mod_err_clear(error_buffer, error_buffer_bytes);
    SparkModuleArtifactReset(artifact);
    SparkJsonDocumentReset(&lc.doc);
    lc.art = artifact;
    lc.err_buf = error_buffer;
    lc.err_cap = error_buffer_bytes;

    SparkStatus st = mod_read_file_buf(record_path, lc.raw, sizeof(lc.raw), &nbytes);
    if (st == SPARK_STATUS_OK)
        st = SparkJsonParseInArena(lc.raw, nbytes, lc.toks, SPARK_MODULE_JSON_MAX_TOKENS, &lc.doc);
    if (st != SPARK_STATUS_OK) {
        SparkSetError(error_buffer, error_buffer_bytes, "cannot parse module record '%s'", record_path);
        return st;
    }
    lc.root = SparkJsonGetRootToken(&lc.doc);
    if (!SparkJsonTokenIsType(&lc.doc, lc.root, SPARK_JSON_TOKEN_OBJECT)) {
        SparkSetError(error_buffer, error_buffer_bytes, "module record root must be an object");
        SparkModuleArtifactReset(artifact);
        SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
    }
    st = mod_load_versions(&lc);
    if (st == SPARK_STATUS_OK)
        st = mod_load_strings(&lc);
    if (st == SPARK_STATUS_OK)
        st = mod_load_validation(&lc);
    if (st != SPARK_STATUS_OK)
        SparkModuleArtifactReset(artifact);
    return st;
}

static SparkStatus mod_compute_id_key(
    const char *mod_id, const char *target, char key[SPARK_SHA256_HEX_BYTES])
{
    SparkSha256Context hctx;
    uint8_t digest[SPARK_SHA256_DIGEST_BYTES];
    if (mod_id == 0 || target == 0 || key == 0)
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    SparkSha256Initialize(&hctx);
    SparkSha256Update(&hctx, mod_id, strlen(mod_id));
    SparkSha256Update(&hctx, kHashSep, sizeof(kHashSep) - 1u);
    SparkSha256Update(&hctx, target, strlen(target));
    SparkSha256Finalize(&hctx, digest);
    SparkSha256DigestToHex(digest, key);
    return SPARK_STATUS_OK;
}

static void mod_hash_field(SparkSha256Context *hctx, const char *val)
{
    const char *s = mod_or_empty(val);
    SparkSha256Update(hctx, s, strlen(s));
    SparkSha256Update(hctx, kHashSep, sizeof(kHashSep) - 1u);
}

static SparkStatus mod_compute_val_key(SparkPublishCtx *ctx)
{
    SparkSha256Context hctx;
    uint8_t digest[SPARK_SHA256_DIGEST_BYTES];
    char abi_s[32];
    char cnt_s[32];
    const SparkModulePublishRequest *req = ctx->req;
    const SparkModulePublishReport *rep = ctx->rep;

    if (!SparkSha256HexIsValid(rep->artifact_sha256) || !SparkSha256HexIsValid(rep->validator_sha256))
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    if (!mod_fmt_fits((int32_t)snprintf(abi_s, sizeof(abi_s), "%u", req->module_abi_version), sizeof(abi_s)) ||
        !mod_fmt_fits((int32_t)snprintf(cnt_s, sizeof(cnt_s), "%u", req->validator_argument_count), sizeof(cnt_s)))
        SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);

    const char *fields[] = {
        req->module_id, req->target, rep->artifact_sha256, SparkModuleLinkKindStr(rep->link_unit_kind),
        req->validation_recipe, rep->validator_sha256, abi_s, req->initialize_symbol,
        req->execute_symbol, req->admit_symbol, req->snapshot_symbol, req->destroy_symbol, cnt_s,
    };
    SparkSha256Initialize(&hctx);
    for (uint32_t i = 0u; i < 13u; ++i)
        mod_hash_field(&hctx, fields[i]);
    for (uint32_t i = 0u; i < req->validator_argument_count; ++i)
        mod_hash_field(&hctx, req->validator_arguments[i]);
    SparkSha256Finalize(&hctx, digest);
    SparkSha256DigestToHex(digest, ctx->val_key);
    return SPARK_STATUS_OK;
}

static bool mod_rec_puts(SparkPublishCtx *ctx, const char *s)
{
    size_t n = strlen(s);
    if (ctx->rec_len + n >= sizeof(ctx->rec_buf))
        return false;
    memcpy(ctx->rec_buf + ctx->rec_len, s, n + 1u);
    ctx->rec_len += n;
    return true;
}

static bool mod_rec_put_u32(SparkPublishCtx *ctx, const char *key, uint32_t val)
{
    char line[96];
    int32_t n = (int32_t)snprintf(line, sizeof(line), "  \"%s\": %u,\n", key, val);
    return mod_fmt_fits(n, sizeof(line)) && mod_rec_puts(ctx, line);
}

static bool mod_rec_put_str(SparkPublishCtx *ctx, const char *key, const char *val, const char *tail)
{
    const char *s = mod_or_empty(val);
    if (!mod_rec_puts(ctx, "  \"") || !mod_rec_puts(ctx, key) || !mod_rec_puts(ctx, "\": \""))
        return false;
    if (!SparkJsonAppendEscaped(ctx->rec_buf, sizeof(ctx->rec_buf), &ctx->rec_len, s, strlen(s)))
        return false;
    ctx->rec_buf[ctx->rec_len] = '\0';
    return mod_rec_puts(ctx, tail);
}

static SparkStatus mod_format_record(SparkPublishCtx *ctx)
{
    const SparkModulePublishRequest *req = ctx->req;
    const SparkModulePublishReport *rep = ctx->rep;
    if (!SparkSha256HexIsValid(rep->artifact_sha256) || !SparkSha256HexIsValid(rep->validator_sha256))
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    const char *pairs[][2] = {
        {"artifact_sha256", rep->artifact_sha256},
        {"link_unit_kind", SparkModuleLinkKindStr(rep->link_unit_kind)},
        {"link_unit", ctx->rel_unit},
        {"validation_recipe", req->validation_recipe},
        {"validator_sha256", rep->validator_sha256},
        {"validation_state", "passed"},
        {"initialize_symbol", req->initialize_symbol},
        {"execute_symbol", req->execute_symbol},
        {"admit_symbol", req->admit_symbol},
        {"snapshot_symbol", req->snapshot_symbol},
        {"destroy_symbol", req->destroy_symbol},
    };
    ctx->rec_len = 0u;
    bool ok = mod_rec_puts(ctx, "{\n") &&
              mod_rec_put_u32(ctx, "schema_version", SPARK_MODULE_ARTIFACT_SCHEMA_VERSION) &&
              mod_rec_put_str(ctx, "module_id", req->module_id, "\",\n");
    ok = ok && mod_rec_put_str(ctx, "target", req->target, "\",\n") &&
         mod_rec_put_u32(ctx, "module_abi_version", req->module_abi_version);
    for (uint32_t i = 0u; i < 11u; ++i)
        ok = ok && mod_rec_put_str(ctx, pairs[i][0], pairs[i][1], (i < 10u) ? "\",\n" : "\"\n}\n");
    if (!ok)
        SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
    return SPARK_STATUS_OK;
}

static SparkStatus mod_check_req_fields(const SparkModulePublishRequest *req, char *ebuf, uint32_t ecap)
{
    if (req == 0)
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    const char *req_strs[] = {
        req->library_root, req->module_id, req->target, req->link_unit_path,
        req->validation_recipe, req->execute_symbol, req->validator_path,
    };
    for (uint32_t i = 0u; i < 7u; ++i) {
        if (req_strs[i] == 0)
            SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    for (uint32_t i = 0u; i < 7u; ++i) {
        if (req_strs[i][0] == '\0' || req->module_abi_version == 0u) {
            SparkSetError(ebuf, ecap, "module publish request contains an empty required field");
            SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
        }
    }
    const char *cap_strs[] = {
        req->module_id, req->target, req->validation_recipe, req->initialize_symbol,
        req->execute_symbol, req->admit_symbol, req->snapshot_symbol, req->destroy_symbol,
    };
    static const uint16_t caps[] = {
        SPARK_MODULE_ID_BYTES, SPARK_MODULE_TARGET_BYTES, SPARK_MODULE_RECIPE_BYTES,
        SPARK_MODULE_SYMBOL_BYTES, SPARK_MODULE_SYMBOL_BYTES, SPARK_MODULE_SYMBOL_BYTES,
        SPARK_MODULE_SYMBOL_BYTES, SPARK_MODULE_SYMBOL_BYTES,
    };
    for (uint32_t i = 0u; i < 8u; ++i) {
        if (strlen(mod_or_empty(cap_strs[i])) >= caps[i]) {
            SparkSetError(ebuf, ecap, "module publish request exceeds an artifact field capacity");
            SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
        }
    }
    return SPARK_STATUS_OK;
}

static SparkStatus mod_validate_request(SparkPublishCtx *ctx)
{
    const SparkModulePublishRequest *req = ctx->req;
    SparkStatus st = mod_check_req_fields(req, ctx->err_buf, ctx->err_cap);
    if (st != SPARK_STATUS_OK)
        return st;
    if (!mod_symbols_valid(req->initialize_symbol, req->execute_symbol,
            req->admit_symbol, req->snapshot_symbol, req->destroy_symbol)) {
        SparkSetError(ctx->err_buf, ctx->err_cap, "module publish request contains an invalid C symbol");
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    if (req->validator_argument_count != 0u && req->validator_arguments == 0) {
        SparkSetError(ctx->err_buf, ctx->err_cap, "module validator arguments are missing");
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    if (req->validator_argument_count > SPARK_MODULE_MAX_VALIDATOR_ARGS) {
        SparkSetError(ctx->err_buf, ctx->err_cap, "module publish request exceeds an artifact field capacity");
        SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
    }
    for (uint32_t i = 0u; i < req->validator_argument_count; ++i) {
        if (req->validator_arguments[i] == 0) {
            SparkSetError(ctx->err_buf, ctx->err_cap, "module validator argument %u is null", i);
            SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
        }
    }
    if (!SparkPathExists(req->link_unit_path)) {
        SparkSetError(ctx->err_buf, ctx->err_cap, "module link unit '%s' does not exist", req->link_unit_path);
        SPARK_FAIL(SPARK_STATUS_NOT_FOUND);
    }
    if (!SparkPathExists(req->validator_path)) {
        SparkSetError(ctx->err_buf, ctx->err_cap, "module validator '%s' does not exist", req->validator_path);
        SPARK_FAIL(SPARK_STATUS_NOT_FOUND);
    }
    if (access(req->validator_path, X_OK) != 0) {
        SparkSetError(ctx->err_buf, ctx->err_cap, "module validator '%s' is not executable", req->validator_path);
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    return SPARK_STATUS_OK;
}

static SparkStatus mod_run_validator(SparkPublishCtx *ctx)
{
    const SparkModulePublishRequest *req = ctx->req;
    char *argv[SPARK_MODULE_MAX_VALIDATOR_ARGS + 3u];
    int32_t exit_code = -1;
    if (req->validator_argument_count > SPARK_MODULE_MAX_VALIDATOR_ARGS)
        SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
    argv[0] = (char *)(uintptr_t)req->validator_path;
    for (uint32_t i = 0u; i < req->validator_argument_count; ++i)
        argv[i + 1u] = (char *)(uintptr_t)req->validator_arguments[i];
    argv[req->validator_argument_count + 1u] = ctx->rep->stored_link_unit_path;
    argv[req->validator_argument_count + 2u] = 0;

    SparkStatus st = SparkRunProcess(req->validator_path, argv, &exit_code);
    if (st != SPARK_STATUS_OK) {
        SparkSetError(ctx->err_buf, ctx->err_cap, "cannot execute validator '%s'", req->validator_path);
        return st;
    }
    if (exit_code != 0) {
        SparkSetError(
            ctx->err_buf, ctx->err_cap, "validator '%s' failed with exit code %d", req->validator_path, exit_code);
        SPARK_FAIL(SPARK_STATUS_VALIDATION_FAILED);
    }
    return SPARK_STATUS_OK;
}

static bool mod_record_matches_ctx(const SparkModuleArtifact *art, const SparkPublishCtx *ctx)
{
    const SparkModulePublishRequest *req = ctx->req;
    const SparkModulePublishReport *rep = ctx->rep;
    if (!art->validated || art->schema_version != SPARK_MODULE_ARTIFACT_SCHEMA_VERSION ||
        art->module_abi_version != req->module_abi_version || art->link_unit_kind != rep->link_unit_kind)
        return false;
    const char *pairs[][2] = {
        {art->module_id, req->module_id},
        {art->target, req->target},
        {art->artifact_sha256, rep->artifact_sha256},
        {art->validator_sha256, rep->validator_sha256},
        {art->validation_recipe, req->validation_recipe},
        {art->initialize_symbol, mod_or_empty(req->initialize_symbol)},
        {art->execute_symbol, req->execute_symbol},
        {art->admit_symbol, mod_or_empty(req->admit_symbol)},
        {art->snapshot_symbol, mod_or_empty(req->snapshot_symbol)},
        {art->destroy_symbol, mod_or_empty(req->destroy_symbol)},
    };
    for (uint32_t i = 0u; i < 10u; ++i) {
        if (strcmp(pairs[i][0], pairs[i][1]) != 0)
            return false;
    }
    return true;
}

static SparkStatus mod_prepare_paths(SparkPublishCtx *ctx)
{
    char dirs[3][SPARK_MODULE_PATH_BYTES];
    char imm_name[SPARK_MODULE_PATH_BYTES];
    char act_name[SPARK_MODULE_PATH_BYTES];
    static const char *const subdirs[3] = {"link_units", "records", "active"};
    const char *root = ctx->req->library_root;
    SparkModulePublishReport *rep = ctx->rep;

    for (uint32_t i = 0u; i < 3u; ++i) {
        if (SparkJoinPath(root, subdirs[i], dirs[i], sizeof(dirs[i])) != SPARK_STATUS_OK)
            SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
        if (SparkCreateDirectories(dirs[i]) != SPARK_STATUS_OK) {
            SparkSetError(
                ctx->err_buf, ctx->err_cap, "cannot create module library directories under '%s'", root);
            SPARK_FAIL(SPARK_STATUS_IO_ERROR);
        }
    }
    if (!mod_fmt_fits((int32_t)snprintf(ctx->rel_unit, sizeof(ctx->rel_unit),
            "link_units/%s.%s", rep->artifact_sha256, ctx->ext), sizeof(ctx->rel_unit)) ||
        !mod_fmt_fits((int32_t)snprintf(imm_name, sizeof(imm_name),
            "%s-%s.json", ctx->id_key, ctx->val_key), sizeof(imm_name)) ||
        !mod_fmt_fits((int32_t)snprintf(act_name, sizeof(act_name), "%s.json", ctx->id_key), sizeof(act_name)))
        SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
    if (SparkJoinPath(root, ctx->rel_unit, rep->stored_link_unit_path,
            sizeof(rep->stored_link_unit_path)) != SPARK_STATUS_OK ||
        SparkJoinPath(dirs[1], imm_name, rep->immutable_record_path,
            sizeof(rep->immutable_record_path)) != SPARK_STATUS_OK ||
        SparkJoinPath(dirs[2], act_name, rep->active_record_path,
            sizeof(rep->active_record_path)) != SPARK_STATUS_OK)
        SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
    return SPARK_STATUS_OK;
}

static SparkStatus mod_verify_stored(SparkPublishCtx *ctx, const char *hash_msg, const char *kind_msg)
{
    char sha[SPARK_SHA256_HEX_BYTES];
    SparkModuleLinkUnitKind kind = SPARK_MODULE_LINK_UNIT_RELOCATABLE_OBJECT;
    SparkModulePublishReport *rep = ctx->rep;

    if (SparkSha256File(rep->stored_link_unit_path, sha) != SPARK_STATUS_OK ||
        strcmp(sha, rep->artifact_sha256) != 0) {
        (void)unlink(rep->stored_link_unit_path);
        SparkSetError(ctx->err_buf, ctx->err_cap, "%s", hash_msg);
        SPARK_FAIL(SPARK_STATUS_HASH_MISMATCH);
    }
    if (mod_detect_link_kind(rep->stored_link_unit_path, &kind, ctx->err_buf, ctx->err_cap) != SPARK_STATUS_OK ||
        kind != rep->link_unit_kind) {
        (void)unlink(rep->stored_link_unit_path);
        SparkSetError(ctx->err_buf, ctx->err_cap, "%s", kind_msg);
        SPARK_FAIL(SPARK_STATUS_HASH_MISMATCH);
    }
    return SPARK_STATUS_OK;
}

static SparkStatus mod_write_records(SparkPublishCtx *ctx)
{
    SparkModulePublishReport *rep = ctx->rep;
    SparkStatus st = mod_format_record(ctx);
    if (st != SPARK_STATUS_OK)
        return st;
    if (!SparkPathExists(rep->immutable_record_path)) {
        st = SparkWriteEntireFileAtomically(rep->immutable_record_path, ctx->rec_buf, ctx->rec_len);
        if (st != SPARK_STATUS_OK) {
            SparkSetError(ctx->err_buf, ctx->err_cap, "cannot write immutable module record");
            return st;
        }
    }
    st = SparkWriteEntireFileAtomically(rep->active_record_path, ctx->rec_buf, ctx->rec_len);
    if (st != SPARK_STATUS_OK)
        SparkSetError(ctx->err_buf, ctx->err_cap, "cannot activate validated module record");
    return st;
}

static SparkStatus mod_hash_publish_inputs(SparkPublishCtx *ctx)
{
    const SparkModulePublishRequest *req = ctx->req;
    SparkModulePublishReport *rep = ctx->rep;
    SparkStatus st = mod_detect_link_kind(req->link_unit_path, &rep->link_unit_kind, ctx->err_buf, ctx->err_cap);
    if (st != SPARK_STATUS_OK)
        return st;
    ctx->ext = mod_link_ext(rep->link_unit_kind);
    if (ctx->ext == 0)
        SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
    st = SparkSha256File(req->link_unit_path, rep->artifact_sha256);
    if (st != SPARK_STATUS_OK) {
        SparkSetError(ctx->err_buf, ctx->err_cap, "cannot hash module link unit '%s'", req->link_unit_path);
        return st;
    }
    st = SparkSha256File(req->validator_path, rep->validator_sha256);
    if (st != SPARK_STATUS_OK) {
        SparkSetError(
            ctx->err_buf, ctx->err_cap, "cannot hash validator executable '%s'", req->validator_path);
        return st;
    }
    st = mod_compute_id_key(req->module_id, req->target, ctx->id_key);
    return st == SPARK_STATUS_OK ? mod_compute_val_key(ctx) : st;
}

static SparkStatus mod_store_and_validate(SparkPublishCtx *ctx)
{
    SparkModuleArtifact existing;
    SparkModulePublishReport *rep = ctx->rep;
    if (!SparkPathExists(rep->stored_link_unit_path)) {
        SparkStatus st = SparkCopyFile(ctx->req->link_unit_path, rep->stored_link_unit_path);
        if (st != SPARK_STATUS_OK) {
            SparkSetError(ctx->err_buf, ctx->err_cap,
                "cannot store module link unit '%s'", rep->stored_link_unit_path);
            return st;
        }
    }
    SparkStatus st = mod_verify_stored(ctx,
        "stored module link-unit hash does not match its content address",
        "stored module link-unit kind mismatch");
    if (st != SPARK_STATUS_OK)
        return st;
    SparkModuleArtifactReset(&existing);
    if (SparkPathExists(rep->immutable_record_path)) {
        st = SparkLoadModuleArtifactRecord(
            rep->immutable_record_path, &existing, ctx->err_buf, ctx->err_cap);
        if (st != SPARK_STATUS_OK)
            return st;
        if (!mod_record_matches_ctx(&existing, ctx)) {
            SparkSetError(ctx->err_buf, ctx->err_cap,
                "existing immutable module record does not match the requested artifact contract");
            SPARK_FAIL(SPARK_STATUS_HASH_MISMATCH);
        }
        rep->validation_reused = true;
        return SPARK_STATUS_OK;
    }
    st = mod_run_validator(ctx);
    rep->validation_reused = false;
    return st;
}

SparkStatus SparkPublishValidatedModule(
    const SparkModulePublishRequest *request,
    SparkModulePublishReport *report,
    char *error_buffer,
    uint32_t error_buffer_bytes)
{
    SparkPublishCtx ctx;
    char val_after[SPARK_SHA256_HEX_BYTES];
    if (report == 0)
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    memset(report, 0, sizeof(*report));
    memset(&ctx, 0, sizeof(ctx));
    ctx.req = request;
    ctx.rep = report;
    ctx.err_buf = error_buffer;
    ctx.err_cap = error_buffer_bytes;
    mod_err_clear(error_buffer, error_buffer_bytes);

    SparkStatus st = mod_validate_request(&ctx);
    if (st == SPARK_STATUS_OK)
        st = mod_hash_publish_inputs(&ctx);
    if (st == SPARK_STATUS_OK)
        st = mod_prepare_paths(&ctx);
    if (st == SPARK_STATUS_OK)
        st = mod_store_and_validate(&ctx);
    if (st == SPARK_STATUS_OK)
        st = mod_verify_stored(&ctx,
            "validator modified the content-addressed module link unit",
            "validator changed the module link-unit kind");
    if (st != SPARK_STATUS_OK)
        return st;
    if (SparkSha256File(request->validator_path, val_after) != SPARK_STATUS_OK ||
        strcmp(val_after, report->validator_sha256) != 0) {
        SparkSetError(
            error_buffer, error_buffer_bytes, "validator executable changed during module publication");
        SPARK_FAIL(SPARK_STATUS_HASH_MISMATCH);
    }
    if (chmod(report->stored_link_unit_path, S_IRUSR | S_IRGRP | S_IROTH) != 0) {
        SparkSetError(error_buffer, error_buffer_bytes, "cannot make validated module link unit read-only");
        SPARK_FAIL(SPARK_STATUS_IO_ERROR);
    }
    return mod_write_records(&ctx);
}

static SparkStatus mod_verify_resolved_unit(const SparkModuleResolveRequest *req, const char *path)
{
    char sha[SPARK_SHA256_HEX_BYTES];
    SparkModuleLinkUnitKind kind = SPARK_MODULE_LINK_UNIT_RELOCATABLE_OBJECT;
    if (SparkSha256File(path, sha) != SPARK_STATUS_OK) {
        SparkSetError(req->error_buffer, req->error_buffer_bytes,
            "validated module link unit '%s' is missing", path);
        SPARK_FAIL(SPARK_STATUS_IO_ERROR);
    }
    if (strcmp(sha, req->artifact->artifact_sha256) != 0) {
        SparkSetError(req->error_buffer, req->error_buffer_bytes,
            "validated module link-unit hash mismatch for '%s'", req->module_id);
        SPARK_FAIL(SPARK_STATUS_HASH_MISMATCH);
    }
    if (mod_detect_link_kind(path, &kind, req->error_buffer, req->error_buffer_bytes) != SPARK_STATUS_OK ||
        kind != req->artifact->link_unit_kind) {
        SparkSetError(req->error_buffer, req->error_buffer_bytes,
            "validated module link-unit kind mismatch for '%s'", req->module_id);
        SPARK_FAIL(SPARK_STATUS_HASH_MISMATCH);
    }
    return SPARK_STATUS_OK;
}

static SparkStatus mod_build_active_path(
    const SparkModuleResolveRequest *req, char *active_path, uint32_t cap)
{
    char id_key[SPARK_SHA256_HEX_BYTES];
    char act_dir[SPARK_MODULE_PATH_BYTES];
    char rec_name[SPARK_MODULE_PATH_BYTES];
    SparkStatus st = mod_compute_id_key(req->module_id, req->target, id_key);
    if (st != SPARK_STATUS_OK)
        return st;
    int32_t n = (int32_t)snprintf(rec_name, sizeof(rec_name), "%s.json", id_key);
    if (SparkJoinPath(req->library_root, "active", act_dir, sizeof(act_dir)) != SPARK_STATUS_OK ||
        !mod_fmt_fits(n, sizeof(rec_name)) ||
        SparkJoinPath(act_dir, rec_name, active_path, cap) != SPARK_STATUS_OK)
        SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
    return SPARK_STATUS_OK;
}

SparkStatus SparkResolveModuleRequest(const SparkModuleResolveRequest *req)
{
    char active_path[SPARK_MODULE_PATH_BYTES];
    char resolved[SPARK_MODULE_PATH_BYTES];
    if (req == 0 || req->library_root == 0 || req->module_id == 0)
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    if (req->target == 0 || req->artifact == 0)
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    mod_err_clear(req->error_buffer, req->error_buffer_bytes);

    SparkStatus st = mod_build_active_path(req, active_path, sizeof(active_path));
    if (st != SPARK_STATUS_OK)
        return st;
    if (!SparkPathExists(active_path)) {
        SparkSetError(req->error_buffer, req->error_buffer_bytes,
            "validated module '%s' for target '%s' is not in the library", req->module_id, req->target);
        SPARK_FAIL(SPARK_STATUS_MODULE_NOT_VALIDATED);
    }
    st = SparkLoadModuleArtifactRecord(
        active_path, req->artifact, req->error_buffer, req->error_buffer_bytes);
    if (st != SPARK_STATUS_OK)
        return st;
    if (strcmp(req->artifact->module_id, req->module_id) != 0 ||
        strcmp(req->artifact->target, req->target) != 0) {
        SparkSetError(req->error_buffer, req->error_buffer_bytes, "active module record identity mismatch");
        SparkModuleArtifactReset(req->artifact);
        SPARK_FAIL(SPARK_STATUS_HASH_MISMATCH);
    }
    st = (req->artifact->link_unit_path[0] == '/')
        ? SparkCopyString(resolved, sizeof(resolved), req->artifact->link_unit_path)
        : SparkJoinPath(req->library_root, req->artifact->link_unit_path, resolved, sizeof(resolved));
    if (st == SPARK_STATUS_OK)
        st = mod_verify_resolved_unit(req, resolved);
    if (st == SPARK_STATUS_OK)
        st = SparkCopyString(req->artifact->link_unit_path, sizeof(req->artifact->link_unit_path), resolved);
    if (st != SPARK_STATUS_OK)
        SparkModuleArtifactReset(req->artifact);
    return st;
}
