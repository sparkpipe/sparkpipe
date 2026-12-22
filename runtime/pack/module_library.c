#include "sparkpipe/spark_module_library.h"
#include "sparkpipe/spark_error_site.h"

#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include "spark_filesystem.h"
#include "sparkpipe/spark_json.h"
#include "sparkpipe/spark_module_abi.h"

#define SPARK_STATIC_ARCHIVE_MAGIC "!<arch>\n"
#define SPARK_THIN_ARCHIVE_MAGIC "!<thin>\n"
#define SPARK_ARCHIVE_MAGIC_BYTES \
    ((uint32_t)(sizeof(SPARK_STATIC_ARCHIVE_MAGIC) - 1u))

static const char g_hash_sep[] = "\n";

typedef struct {
    char *buf;
    uint32_t cap;
} MlErr;

typedef struct {
    const char *name;
    char *dst;
    uint32_t cap;
    bool allow_empty;
} MlStrField;

typedef struct {
    char *vals[9];
} MlEscFields;

typedef struct {
    const SparkModulePublishRequest *req;
    SparkModulePublishReport *rep;
    MlErr err;
    char id_key[SPARK_SHA256_HEX_BYTES];
    char val_key[SPARK_SHA256_HEX_BYTES];
    char units_dir[SPARK_MODULE_PATH_BYTES];
    char recs_dir[SPARK_MODULE_PATH_BYTES];
    char active_dir[SPARK_MODULE_PATH_BYTES];
    char rel_unit[SPARK_MODULE_PATH_BYTES];
    char imm_name[SPARK_MODULE_PATH_BYTES];
    char act_name[SPARK_MODULE_PATH_BYTES];
    const char *unit_ext;
} MlPubCtx;

static void *ml_alloc(size_t bytes)
{
    return malloc(bytes);
}

static void *ml_alloc_zero(size_t count, size_t elem_size)
{
    return calloc(count, elem_size);
}

static void ml_free(void *ptr)
{
    free(ptr);
}

static void ml_free_esc(MlEscFields *esc)
{
    uint32_t i;

    for (i = 0u; i < 9u; ++i) {
        ml_free(esc->vals[i]);
        esc->vals[i] = 0;
    }
}

static const char *ml_opt_str(const char *s)
{
    return s != 0 ? s : "";
}

static SparkStatus ml_copy_json_str(const SparkJsonDocument *doc, int32_t root_tok,
    const MlStrField *f, const MlErr *err)
{
    int32_t tok;
    char *text;
    SparkStatus status;

    tok = SparkJsonFindObjectMember(doc, root_tok, f->name);
    if (tok < 0 || !SparkJsonTokenIsType(doc, tok, SPARK_JSON_TOKEN_STRING)) {
        SparkSetError(err->buf, err->cap, "module record field '%s' is missing", f->name);
        SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
    }
    status = SparkJsonCopyString(doc, tok, &text);
    if (status != SPARK_STATUS_OK) return status;
    if (!f->allow_empty && text[0] == '\0') {
        SparkSetError(err->buf, err->cap, "module record field '%s' is empty", f->name);
        ml_free(text);
        SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
    }
    status = SparkCopyString(f->dst, f->cap, text);
    ml_free(text);
    if (status != SPARK_STATUS_OK) {
        SparkSetError(err->buf, err->cap, "module record field '%s' is too long", f->name);
    }
    return status;
}

const char *SparkModuleLinkUnitKindToString(SparkModuleLinkUnitKind link_unit_kind)
{
    switch (link_unit_kind) {
        case SPARK_MODULE_LINK_UNIT_RELOCATABLE_OBJECT: return "relocatable_object";
        case SPARK_MODULE_LINK_UNIT_STATIC_ARCHIVE: return "static_archive";
        default: return "invalid";
    }
}

static SparkStatus ml_parse_unit_kind(const char *text, SparkModuleLinkUnitKind *kind)
{
    if (text == 0 || kind == 0) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    if (strcmp(text, "relocatable_object") == 0) {
        *kind = SPARK_MODULE_LINK_UNIT_RELOCATABLE_OBJECT;
        return SPARK_STATUS_OK;
    }
    if (strcmp(text, "static_archive") == 0) {
        *kind = SPARK_MODULE_LINK_UNIT_STATIC_ARCHIVE;
        return SPARK_STATUS_OK;
    }
    SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
}

static SparkStatus ml_detect_unit_kind(const char *path, SparkModuleLinkUnitKind *kind,
    const MlErr *err)
{
    FILE *file;
    uint8_t magic[SPARK_ARCHIVE_MAGIC_BYTES];
    size_t nread;
    int32_t close_rc;

    if (path == 0 || kind == 0) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    file = fopen(path, "rb");
    if (file == 0) {
        SparkSetError(err->buf, err->cap, "cannot open module link unit '%s'", path);
        SPARK_FAIL(SPARK_STATUS_IO_ERROR);
    }
    memset(magic, 0, sizeof(magic));
    nread = fread(magic, 1u, sizeof(magic), file);
    if (ferror(file) != 0) {
        fclose(file);
        SparkSetError(err->buf, err->cap, "cannot read module link unit '%s'", path);
        SPARK_FAIL(SPARK_STATUS_IO_ERROR);
    }
    close_rc = (int32_t)fclose(file);
    if (close_rc != 0) {
        SparkSetError(err->buf, err->cap, "cannot close module link unit '%s'", path);
        SPARK_FAIL(SPARK_STATUS_IO_ERROR);
    }
    if (nread == sizeof(magic) && memcmp(magic, SPARK_THIN_ARCHIVE_MAGIC, sizeof(magic)) == 0) {
        SparkSetError(err->buf, err->cap,
            "thin archive '%s' is not self-contained and cannot be published", path);
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    if (nread == sizeof(magic) && memcmp(magic, SPARK_STATIC_ARCHIVE_MAGIC, sizeof(magic)) == 0) {
        *kind = SPARK_MODULE_LINK_UNIT_STATIC_ARCHIVE;
    } else {
        *kind = SPARK_MODULE_LINK_UNIT_RELOCATABLE_OBJECT;
    }
    return SPARK_STATUS_OK;
}

static const char *ml_unit_ext(SparkModuleLinkUnitKind kind)
{
    if (kind == SPARK_MODULE_LINK_UNIT_STATIC_ARCHIVE) return "a";
    if (kind == SPARK_MODULE_LINK_UNIT_RELOCATABLE_OBJECT) return "o";
    return 0;
}

void SparkModuleArtifactReset(SparkModuleArtifact *artifact)
{
    if (artifact == 0) return;
    memset(artifact, 0, sizeof(*artifact));
}

static SparkStatus ml_load_header(const SparkJsonDocument *doc, int32_t root_tok,
    SparkModuleArtifact *art, const MlErr *err)
{
    int32_t tok;
    char *kind_text;
    SparkStatus status;

    tok = SparkJsonFindObjectMember(doc, root_tok, "schema_version");
    if (tok < 0 || SparkJsonGetUInt32(doc, tok, &art->schema_version) != SPARK_STATUS_OK ||
        art->schema_version != SPARK_MODULE_ARTIFACT_SCHEMA_VERSION) {
        SparkSetError(err->buf, err->cap, "unsupported module record schema_version");
        SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
    }
    tok = SparkJsonFindObjectMember(doc, root_tok, "module_abi_version");
    if (tok < 0 || SparkJsonGetUInt32(doc, tok, &art->module_abi_version) != SPARK_STATUS_OK ||
        art->module_abi_version == 0u) {
        SparkSetError(err->buf, err->cap, "module record has invalid module_abi_version");
        SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
    }
    tok = SparkJsonFindObjectMember(doc, root_tok, "link_unit_kind");
    if (tok < 0 || SparkJsonCopyString(doc, tok, &kind_text) != SPARK_STATUS_OK) {
        SparkSetError(err->buf, err->cap, "module record link_unit_kind is missing");
        SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
    }
    status = ml_parse_unit_kind(kind_text, &art->link_unit_kind);
    ml_free(kind_text);
    if (status != SPARK_STATUS_OK) {
        SparkSetError(err->buf, err->cap, "module record has invalid link_unit_kind");
        SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
    }
    return SPARK_STATUS_OK;
}

static SparkStatus ml_load_strings(const SparkJsonDocument *doc, int32_t root_tok,
    SparkModuleArtifact *art, const MlErr *err)
{
    const MlStrField fields[] = {
        {"module_id", art->module_id, (uint32_t)sizeof(art->module_id), false},
        {"target", art->target, (uint32_t)sizeof(art->target), false},
        {"artifact_sha256", art->artifact_sha256, (uint32_t)sizeof(art->artifact_sha256), false},
        {"link_unit", art->link_unit_path, (uint32_t)sizeof(art->link_unit_path), false},
        {"validation_recipe", art->validation_recipe, (uint32_t)sizeof(art->validation_recipe), false},
        {"validator_sha256", art->validator_sha256, (uint32_t)sizeof(art->validator_sha256), false},
        {"initialize_symbol", art->initialize_symbol, (uint32_t)sizeof(art->initialize_symbol), true},
        {"execute_symbol", art->execute_symbol, (uint32_t)sizeof(art->execute_symbol), false},
        {"admit_symbol", art->admit_symbol, (uint32_t)sizeof(art->admit_symbol), true},
        {"snapshot_symbol", art->snapshot_symbol, (uint32_t)sizeof(art->snapshot_symbol), true},
        {"destroy_symbol", art->destroy_symbol, (uint32_t)sizeof(art->destroy_symbol), true},
    };
    uint32_t i;

    for (i = 0u; i < (uint32_t)(sizeof(fields) / sizeof(fields[0])); ++i) {
        SparkStatus status = ml_copy_json_str(doc, root_tok, &fields[i], err);
        if (status != SPARK_STATUS_OK) return status;
    }
    return SPARK_STATUS_OK;
}

static bool ml_symbols_valid(const char *init_s, const char *exec_s, const char *admit_s,
    const char *snap_s, const char *dest_s)
{
    if (!SparkCIdentifierIsValid(init_s, true)) return false;
    if (!SparkCIdentifierIsValid(exec_s, false)) return false;
    if (!SparkCIdentifierIsValid(admit_s, true)) return false;
    if (!SparkCIdentifierIsValid(snap_s, true)) return false;
    return SparkCIdentifierIsValid(dest_s, true);
}

static SparkStatus ml_load_body(const SparkJsonDocument *doc, SparkModuleArtifact *art,
    const MlErr *err)
{
    int32_t root_tok;
    int32_t tok;
    char *val_state;
    SparkStatus status;

    root_tok = SparkJsonGetRootToken(doc);
    if (!SparkJsonTokenIsType(doc, root_tok, SPARK_JSON_TOKEN_OBJECT)) {
        SparkSetError(err->buf, err->cap, "module record root must be an object");
        SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
    }
    status = ml_load_header(doc, root_tok, art, err);
    if (status != SPARK_STATUS_OK) return status;
    status = ml_load_strings(doc, root_tok, art, err);
    if (status != SPARK_STATUS_OK) return status;

    tok = SparkJsonFindObjectMember(doc, root_tok, "validation_state");
    if (tok < 0 || SparkJsonCopyString(doc, tok, &val_state) != SPARK_STATUS_OK) {
        SparkSetError(err->buf, err->cap, "module record validation_state is missing");
        SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
    }
    art->validated = strcmp(val_state, "passed") == 0;
    ml_free(val_state);
    if (!art->validated) {
        SparkSetError(err->buf, err->cap, "module record is not validated");
        SPARK_FAIL(SPARK_STATUS_MODULE_NOT_VALIDATED);
    }
    if (!SparkSha256HexIsValid(art->artifact_sha256) || !SparkSha256HexIsValid(art->validator_sha256)) {
        SparkSetError(err->buf, err->cap, "module record artifact or validator hash is invalid");
        SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
    }
    if (!ml_symbols_valid(art->initialize_symbol, art->execute_symbol, art->admit_symbol,
            art->snapshot_symbol, art->destroy_symbol)) {
        SparkSetError(err->buf, err->cap, "module record contains an invalid C symbol");
        SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
    }
    return SPARK_STATUS_OK;
}

SparkStatus SparkLoadModuleArtifactRecord(const char *record_path, SparkModuleArtifact *artifact,
    char *error_buffer, uint32_t error_buffer_bytes)
{
    SparkJsonDocument doc;
    MlErr err = {error_buffer, error_buffer_bytes};
    SparkStatus status;

    if (record_path == 0 || artifact == 0) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    if (error_buffer != 0 && error_buffer_bytes != 0u) error_buffer[0] = '\0';
    SparkModuleArtifactReset(artifact);
    SparkJsonDocumentReset(&doc);

    status = SparkJsonLoadFile(record_path, &doc);
    if (status != SPARK_STATUS_OK) {
        SparkSetError(err.buf, err.cap, "cannot parse module record '%s'", record_path);
        return status;
    }
    status = ml_load_body(&doc, artifact, &err);
    SparkJsonDocumentDestroy(&doc);
    if (status != SPARK_STATUS_OK) SparkModuleArtifactReset(artifact);
    return status;
}

static SparkStatus ml_identity_key(const char *module_id, const char *target,
    char key[SPARK_SHA256_HEX_BYTES])
{
    SparkSha256Context ctx;
    uint8_t digest[SPARK_SHA256_DIGEST_BYTES];

    if (module_id == 0 || target == 0 || key == 0) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    SparkSha256Initialize(&ctx);
    SparkSha256Update(&ctx, module_id, strlen(module_id));
    SparkSha256Update(&ctx, g_hash_sep, sizeof(g_hash_sep) - 1u);
    SparkSha256Update(&ctx, target, strlen(target));
    SparkSha256Finalize(&ctx, digest);
    SparkSha256DigestToHex(digest, key);
    return SPARK_STATUS_OK;
}

static void ml_hash_field(SparkSha256Context *ctx, const char *field)
{
    const char *val = ml_opt_str(field);

    SparkSha256Update(ctx, val, strlen(val));
    SparkSha256Update(ctx, g_hash_sep, sizeof(g_hash_sep) - 1u);
}

static SparkStatus ml_validation_key(const SparkModulePublishRequest *req,
    SparkModuleLinkUnitKind kind, const char *art_sha, const char *val_sha,
    char key[SPARK_SHA256_HEX_BYTES])
{
    SparkSha256Context ctx;
    uint8_t digest[SPARK_SHA256_DIGEST_BYTES];
    char abi_txt[32];
    char argc_txt[32];
    uint32_t i;

    if (req == 0 || art_sha == 0 || val_sha == 0 || key == 0) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    if (!SparkSha256HexIsValid(art_sha) || !SparkSha256HexIsValid(val_sha)) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    if (snprintf(abi_txt, sizeof(abi_txt), "%" PRIu32, req->module_abi_version) < 0 ||
        snprintf(argc_txt, sizeof(argc_txt), "%" PRIu32, req->validator_argument_count) < 0) {
        SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
    }
    SparkSha256Initialize(&ctx);
    ml_hash_field(&ctx, req->module_id);
    ml_hash_field(&ctx, req->target);
    ml_hash_field(&ctx, art_sha);
    ml_hash_field(&ctx, SparkModuleLinkUnitKindToString(kind));
    ml_hash_field(&ctx, req->validation_recipe);
    ml_hash_field(&ctx, val_sha);
    ml_hash_field(&ctx, abi_txt);
    ml_hash_field(&ctx, req->initialize_symbol);
    ml_hash_field(&ctx, req->execute_symbol);
    ml_hash_field(&ctx, req->admit_symbol);
    ml_hash_field(&ctx, req->snapshot_symbol);
    ml_hash_field(&ctx, req->destroy_symbol);
    ml_hash_field(&ctx, argc_txt);
    for (i = 0u; i < req->validator_argument_count; ++i) {
        ml_hash_field(&ctx, req->validator_arguments[i]);
    }
    SparkSha256Finalize(&ctx, digest);
    SparkSha256DigestToHex(digest, key);
    return SPARK_STATUS_OK;
}

static SparkStatus ml_escape_fields(const SparkModulePublishRequest *req,
    const char *rel_unit, MlEscFields *esc)
{
    const char *raw[9];
    uint32_t i;

    memset(esc, 0, sizeof(*esc));
    raw[0] = req->module_id;
    raw[1] = req->target;
    raw[2] = rel_unit;
    raw[3] = req->validation_recipe;
    raw[4] = ml_opt_str(req->initialize_symbol);
    raw[5] = req->execute_symbol;
    raw[6] = ml_opt_str(req->admit_symbol);
    raw[7] = ml_opt_str(req->snapshot_symbol);
    raw[8] = ml_opt_str(req->destroy_symbol);
    for (i = 0u; i < 9u; ++i) {
        esc->vals[i] = SparkJsonEscapeString(raw[i]);
        if (esc->vals[i] == 0) {
            ml_free_esc(esc);
            SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
        }
    }
    return SPARK_STATUS_OK;
}

static SparkStatus ml_format_record(const MlPubCtx *ctx, char **record_text, size_t *record_bytes)
{
    MlEscFields esc;
    int32_t nbytes;
    char *buf;
    const SparkModulePublishRequest *req = ctx->req;
    const SparkModulePublishReport *rep = ctx->rep;

    if (req == 0 || record_text == 0 || record_bytes == 0) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    if (!SparkSha256HexIsValid(rep->artifact_sha256) || !SparkSha256HexIsValid(rep->validator_sha256)) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    *record_text = 0;
    *record_bytes = 0u;
    if (ml_escape_fields(req, ctx->rel_unit, &esc) != SPARK_STATUS_OK) {
        SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
    }

#define ML_REC_FMT \
    "{\n" \
    "  \"schema_version\": %" PRIu32 ",\n" \
    "  \"module_id\": \"%s\",\n" \
    "  \"target\": \"%s\",\n" \
    "  \"module_abi_version\": %" PRIu32 ",\n" \
    "  \"artifact_sha256\": \"%s\",\n" \
    "  \"link_unit_kind\": \"%s\",\n" \
    "  \"link_unit\": \"%s\",\n" \
    "  \"validation_recipe\": \"%s\",\n" \
    "  \"validator_sha256\": \"%s\",\n" \
    "  \"validation_state\": \"passed\",\n" \
    "  \"initialize_symbol\": \"%s\",\n" \
    "  \"execute_symbol\": \"%s\",\n" \
    "  \"admit_symbol\": \"%s\",\n" \
    "  \"snapshot_symbol\": \"%s\",\n" \
    "  \"destroy_symbol\": \"%s\"\n" \
    "}\n"

#define ML_REC_ARGS \
    (uint32_t)SPARK_MODULE_ARTIFACT_SCHEMA_VERSION, esc.vals[0], esc.vals[1], \
    req->module_abi_version, rep->artifact_sha256, \
    SparkModuleLinkUnitKindToString(rep->link_unit_kind), esc.vals[2], esc.vals[3], \
    rep->validator_sha256, esc.vals[4], esc.vals[5], esc.vals[6], esc.vals[7], esc.vals[8]

    nbytes = (int32_t)snprintf(0, 0, ML_REC_FMT, ML_REC_ARGS);
    buf = nbytes >= 0 ? (char *)ml_alloc((size_t)nbytes + 1u) : 0;
    if (buf == 0 || (int32_t)snprintf(buf, (size_t)nbytes + 1u, ML_REC_FMT, ML_REC_ARGS) != nbytes) {
        ml_free(buf);
        ml_free_esc(&esc);
        SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
    }

#undef ML_REC_ARGS
#undef ML_REC_FMT

    ml_free_esc(&esc);
    *record_text = buf;
    *record_bytes = (size_t)nbytes;
    return SPARK_STATUS_OK;
}

static bool ml_req_has_nulls(const SparkModulePublishRequest *r)
{
    if (r == 0 || r->library_root == 0 || r->module_id == 0 || r->target == 0) return true;
    return r->link_unit_path == 0 || r->validation_recipe == 0 ||
        r->execute_symbol == 0 || r->validator_path == 0;
}

static bool ml_req_has_empty(const SparkModulePublishRequest *r)
{
    if (r->library_root[0] == '\0' || r->module_id[0] == '\0' || r->target[0] == '\0') return true;
    if (r->link_unit_path[0] == '\0' || r->validation_recipe[0] == '\0') return true;
    return r->execute_symbol[0] == '\0' || r->validator_path[0] == '\0' || r->module_abi_version == 0u;
}

static bool ml_req_exceeds_cap(const SparkModulePublishRequest *r)
{
    if (strlen(r->module_id) >= SPARK_MODULE_ID_BYTES || strlen(r->target) >= SPARK_MODULE_TARGET_BYTES) {
        return true;
    }
    if (strlen(r->validation_recipe) >= SPARK_MODULE_RECIPE_BYTES) return true;
    if (strlen(ml_opt_str(r->initialize_symbol)) >= SPARK_MODULE_SYMBOL_BYTES ||
        strlen(r->execute_symbol) >= SPARK_MODULE_SYMBOL_BYTES) {
        return true;
    }
    return strlen(ml_opt_str(r->admit_symbol)) >= SPARK_MODULE_SYMBOL_BYTES ||
        strlen(ml_opt_str(r->snapshot_symbol)) >= SPARK_MODULE_SYMBOL_BYTES ||
        strlen(ml_opt_str(r->destroy_symbol)) >= SPARK_MODULE_SYMBOL_BYTES;
}

static SparkStatus ml_validate_files(const SparkModulePublishRequest *req, const MlErr *err)
{
    uint32_t i;

    if (req->validator_argument_count != 0u && req->validator_arguments == 0) {
        SparkSetError(err->buf, err->cap, "module validator arguments are missing");
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    for (i = 0u; i < req->validator_argument_count; ++i) {
        if (req->validator_arguments[i] == 0) {
            SparkSetError(err->buf, err->cap, "module validator argument %" PRIu32 " is null", i);
            SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
        }
    }
    if (!SparkPathExists(req->link_unit_path)) {
        SparkSetError(err->buf, err->cap, "module link unit '%s' does not exist", req->link_unit_path);
        SPARK_FAIL(SPARK_STATUS_NOT_FOUND);
    }
    if (!SparkPathExists(req->validator_path)) {
        SparkSetError(err->buf, err->cap, "module validator '%s' does not exist", req->validator_path);
        SPARK_FAIL(SPARK_STATUS_NOT_FOUND);
    }
    if (access(req->validator_path, X_OK) != 0) {
        SparkSetError(err->buf, err->cap, "module validator '%s' is not executable", req->validator_path);
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    return SPARK_STATUS_OK;
}

static SparkStatus ml_validate_req(const SparkModulePublishRequest *req, const MlErr *err)
{
    if (ml_req_has_nulls(req)) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    if (ml_req_has_empty(req)) {
        SparkSetError(err->buf, err->cap, "module publish request contains an empty required field");
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    if (ml_req_exceeds_cap(req)) {
        SparkSetError(err->buf, err->cap, "module publish request exceeds an artifact field capacity");
        SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
    }
    if (!ml_symbols_valid(ml_opt_str(req->initialize_symbol), req->execute_symbol,
            ml_opt_str(req->admit_symbol), ml_opt_str(req->snapshot_symbol),
            ml_opt_str(req->destroy_symbol))) {
        SparkSetError(err->buf, err->cap, "module publish request contains an invalid C symbol");
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    return ml_validate_files(req, err);
}

static SparkStatus ml_run_validator(const SparkModulePublishRequest *req, const char *stored_path,
    const MlErr *err)
{
    char **args;
    uint32_t i;
    int32_t exit_code;
    SparkStatus status;

    if (req->validator_path == 0 || req->validator_path[0] == '\0') {
        SparkSetError(err->buf, err->cap, "new module artifacts require a validator executable");
        SPARK_FAIL(SPARK_STATUS_MODULE_NOT_VALIDATED);
    }
    args = (char **)ml_alloc_zero((size_t)req->validator_argument_count + 3u, sizeof(*args));
    if (args == 0) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
    args[0] = (char *)req->validator_path;
    for (i = 0u; i < req->validator_argument_count; ++i) {
        args[i + 1u] = (char *)req->validator_arguments[i];
    }
    args[req->validator_argument_count + 1u] = (char *)stored_path;
    args[req->validator_argument_count + 2u] = 0;

    status = SparkRunProcess(req->validator_path, args, &exit_code);
    ml_free(args);
    if (status != SPARK_STATUS_OK) {
        SparkSetError(err->buf, err->cap, "cannot execute validator '%s'", req->validator_path);
        return status;
    }
    if (exit_code != 0) {
        SparkSetError(err->buf, err->cap, "validator '%s' failed with exit code %" PRId32,
            req->validator_path, exit_code);
        SPARK_FAIL(SPARK_STATUS_VALIDATION_FAILED);
    }
    return SPARK_STATUS_OK;
}

static bool ml_record_matches(const SparkModuleArtifact *art, const MlPubCtx *ctx)
{
    const SparkModulePublishRequest *req = ctx->req;
    const SparkModulePublishReport *rep = ctx->rep;

    if (art == 0 || req == 0 || !art->validated) return false;
    if (art->schema_version != SPARK_MODULE_ARTIFACT_SCHEMA_VERSION) return false;
    if (art->module_abi_version != req->module_abi_version) return false;
    if (art->link_unit_kind != rep->link_unit_kind) return false;
    if (strcmp(art->module_id, req->module_id) != 0 || strcmp(art->target, req->target) != 0) return false;
    if (strcmp(art->artifact_sha256, rep->artifact_sha256) != 0 ||
        strcmp(art->validator_sha256, rep->validator_sha256) != 0) {
        return false;
    }
    if (strcmp(art->validation_recipe, req->validation_recipe) != 0) return false;
    if (strcmp(art->initialize_symbol, ml_opt_str(req->initialize_symbol)) != 0 ||
        strcmp(art->execute_symbol, req->execute_symbol) != 0) {
        return false;
    }
    if (strcmp(art->admit_symbol, ml_opt_str(req->admit_symbol)) != 0 ||
        strcmp(art->snapshot_symbol, ml_opt_str(req->snapshot_symbol)) != 0) {
        return false;
    }
    return strcmp(art->destroy_symbol, ml_opt_str(req->destroy_symbol)) == 0;
}

static SparkStatus ml_pub_prepare_dirs(MlPubCtx *ctx)
{
    const char *root = ctx->req->library_root;

    if (SparkJoinPath(root, "link_units", ctx->units_dir, sizeof(ctx->units_dir)) != SPARK_STATUS_OK ||
        SparkJoinPath(root, "records", ctx->recs_dir, sizeof(ctx->recs_dir)) != SPARK_STATUS_OK ||
        SparkJoinPath(root, "active", ctx->active_dir, sizeof(ctx->active_dir)) != SPARK_STATUS_OK) {
        SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
    }
    if (SparkCreateDirectories(ctx->units_dir) != SPARK_STATUS_OK ||
        SparkCreateDirectories(ctx->recs_dir) != SPARK_STATUS_OK ||
        SparkCreateDirectories(ctx->active_dir) != SPARK_STATUS_OK) {
        SparkSetError(ctx->err.buf, ctx->err.cap, "cannot create module library directories under '%s'", root);
        SPARK_FAIL(SPARK_STATUS_IO_ERROR);
    }
    return SPARK_STATUS_OK;
}

static SparkStatus ml_pub_prepare_paths(MlPubCtx *ctx)
{
    SparkModulePublishReport *rep = ctx->rep;
    SparkStatus status;

    status = ml_pub_prepare_dirs(ctx);
    if (status != SPARK_STATUS_OK) return status;
    if ((int32_t)snprintf(ctx->rel_unit, sizeof(ctx->rel_unit), "link_units/%s.%s",
            rep->artifact_sha256, ctx->unit_ext) >= (int32_t)sizeof(ctx->rel_unit) ||
        SparkJoinPath(ctx->req->library_root, ctx->rel_unit, rep->stored_link_unit_path,
            sizeof(rep->stored_link_unit_path)) != SPARK_STATUS_OK) {
        SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
    }
    if ((int32_t)snprintf(ctx->imm_name, sizeof(ctx->imm_name), "%s-%s.json",
            ctx->id_key, ctx->val_key) >= (int32_t)sizeof(ctx->imm_name) ||
        SparkJoinPath(ctx->recs_dir, ctx->imm_name, rep->immutable_record_path,
            sizeof(rep->immutable_record_path)) != SPARK_STATUS_OK) {
        SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
    }
    if ((int32_t)snprintf(ctx->act_name, sizeof(ctx->act_name), "%s.json", ctx->id_key) >=
            (int32_t)sizeof(ctx->act_name) ||
        SparkJoinPath(ctx->active_dir, ctx->act_name, rep->active_record_path,
            sizeof(rep->active_record_path)) != SPARK_STATUS_OK) {
        SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
    }
    return SPARK_STATUS_OK;
}

static SparkStatus ml_verify_stored_unit(MlPubCtx *ctx, const char *hash_msg, const char *kind_msg)
{
    char hash[SPARK_SHA256_HEX_BYTES];
    SparkModuleLinkUnitKind kind;
    SparkModulePublishReport *rep = ctx->rep;

    if (SparkSha256File(rep->stored_link_unit_path, hash) != SPARK_STATUS_OK ||
        strcmp(hash, rep->artifact_sha256) != 0) {
        unlink(rep->stored_link_unit_path);
        SparkSetError(ctx->err.buf, ctx->err.cap, "%s", hash_msg);
        SPARK_FAIL(SPARK_STATUS_HASH_MISMATCH);
    }
    if (ml_detect_unit_kind(rep->stored_link_unit_path, &kind, &ctx->err) != SPARK_STATUS_OK ||
        kind != rep->link_unit_kind) {
        unlink(rep->stored_link_unit_path);
        SparkSetError(ctx->err.buf, ctx->err.cap, "%s", kind_msg);
        SPARK_FAIL(SPARK_STATUS_HASH_MISMATCH);
    }
    return SPARK_STATUS_OK;
}

static SparkStatus ml_pub_hash_inputs(MlPubCtx *ctx)
{
    const SparkModulePublishRequest *req = ctx->req;
    SparkModulePublishReport *rep = ctx->rep;
    SparkStatus status;

    status = ml_detect_unit_kind(req->link_unit_path, &rep->link_unit_kind, &ctx->err);
    if (status != SPARK_STATUS_OK) return status;
    ctx->unit_ext = ml_unit_ext(rep->link_unit_kind);
    if (ctx->unit_ext == 0) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
    status = SparkSha256File(req->link_unit_path, rep->artifact_sha256);
    if (status != SPARK_STATUS_OK) {
        SparkSetError(ctx->err.buf, ctx->err.cap, "cannot hash module link unit '%s'", req->link_unit_path);
        return status;
    }
    status = SparkSha256File(req->validator_path, rep->validator_sha256);
    if (status != SPARK_STATUS_OK) {
        SparkSetError(ctx->err.buf, ctx->err.cap, "cannot hash validator executable '%s'", req->validator_path);
        return status;
    }
    status = ml_identity_key(req->module_id, req->target, ctx->id_key);
    if (status != SPARK_STATUS_OK) return status;
    return ml_validation_key(req, rep->link_unit_kind, rep->artifact_sha256,
        rep->validator_sha256, ctx->val_key);
}

static SparkStatus ml_pub_validate_unit(MlPubCtx *ctx)
{
    SparkModuleArtifact existing;
    SparkModulePublishReport *rep = ctx->rep;
    char val_after[SPARK_SHA256_HEX_BYTES];
    SparkStatus status;

    SparkModuleArtifactReset(&existing);
    if (SparkPathExists(rep->immutable_record_path)) {
        status = SparkLoadModuleArtifactRecord(rep->immutable_record_path, &existing,
            ctx->err.buf, ctx->err.cap);
        if (status != SPARK_STATUS_OK) return status;
        if (!ml_record_matches(&existing, ctx)) {
            SparkSetError(ctx->err.buf, ctx->err.cap,
                "existing immutable module record does not match the requested artifact contract");
            SPARK_FAIL(SPARK_STATUS_HASH_MISMATCH);
        }
        rep->validation_reused = true;
    } else {
        status = ml_run_validator(ctx->req, rep->stored_link_unit_path, &ctx->err);
        if (status != SPARK_STATUS_OK) return status;
        rep->validation_reused = false;
    }
    status = ml_verify_stored_unit(ctx, "validator modified the content-addressed module link unit",
        "validator changed the module link-unit kind");
    if (status != SPARK_STATUS_OK) return status;
    if (SparkSha256File(ctx->req->validator_path, val_after) != SPARK_STATUS_OK ||
        strcmp(val_after, rep->validator_sha256) != 0) {
        SparkSetError(ctx->err.buf, ctx->err.cap, "validator executable changed during module publication");
        SPARK_FAIL(SPARK_STATUS_HASH_MISMATCH);
    }
    return SPARK_STATUS_OK;
}

static SparkStatus ml_pub_write_records(MlPubCtx *ctx)
{
    char *record_text;
    size_t record_bytes;
    SparkStatus status;
    SparkModulePublishReport *rep = ctx->rep;

    status = ml_format_record(ctx, &record_text, &record_bytes);
    if (status != SPARK_STATUS_OK) return status;
    if (!SparkPathExists(rep->immutable_record_path)) {
        status = SparkWriteEntireFileAtomically(rep->immutable_record_path, record_text, record_bytes);
        if (status != SPARK_STATUS_OK) {
            ml_free(record_text);
            SparkSetError(ctx->err.buf, ctx->err.cap, "cannot write immutable module record");
            return status;
        }
    }
    status = SparkWriteEntireFileAtomically(rep->active_record_path, record_text, record_bytes);
    ml_free(record_text);
    if (status != SPARK_STATUS_OK) {
        SparkSetError(ctx->err.buf, ctx->err.cap, "cannot activate validated module record");
    }
    return status;
}

SparkStatus SparkPublishValidatedModule(const SparkModulePublishRequest *request,
    SparkModulePublishReport *report, char *error_buffer, uint32_t error_buffer_bytes)
{
    MlPubCtx ctx;
    SparkStatus status;

    if (report == 0) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    memset(report, 0, sizeof(*report));
    if (error_buffer != 0 && error_buffer_bytes != 0u) error_buffer[0] = '\0';
    memset(&ctx, 0, sizeof(ctx));
    ctx.req = request;
    ctx.rep = report;
    ctx.err.buf = error_buffer;
    ctx.err.cap = error_buffer_bytes;

    status = ml_validate_req(request, &ctx.err);
    if (status != SPARK_STATUS_OK) return status;
    status = ml_pub_hash_inputs(&ctx);
    if (status != SPARK_STATUS_OK) return status;
    status = ml_pub_prepare_paths(&ctx);
    if (status != SPARK_STATUS_OK) return status;
    if (!SparkPathExists(report->stored_link_unit_path)) {
        status = SparkCopyFile(request->link_unit_path, report->stored_link_unit_path);
        if (status != SPARK_STATUS_OK) {
            SparkSetError(ctx.err.buf, ctx.err.cap,
                "cannot store module link unit '%s'", report->stored_link_unit_path);
            return status;
        }
    }
    status = ml_verify_stored_unit(&ctx,
        "stored module link-unit hash does not match its content address",
        "stored module link-unit kind mismatch");
    if (status != SPARK_STATUS_OK) return status;
    status = ml_pub_validate_unit(&ctx);
    if (status != SPARK_STATUS_OK) return status;
    if (chmod(report->stored_link_unit_path, S_IRUSR | S_IRGRP | S_IROTH) != 0) {
        SparkSetError(ctx.err.buf, ctx.err.cap, "cannot make validated module link unit read-only");
        SPARK_FAIL(SPARK_STATUS_IO_ERROR);
    }
    return ml_pub_write_records(&ctx);
}

static SparkStatus ml_resolve_unit(const char *library_root, const char *module_id,
    SparkModuleArtifact *art, const MlErr *err)
{
    char resolved[SPARK_MODULE_PATH_BYTES];
    char actual_hash[SPARK_SHA256_HEX_BYTES];
    SparkModuleLinkUnitKind actual_kind;
    SparkStatus status;

    if (art->link_unit_path[0] == '/') {
        status = SparkCopyString(resolved, sizeof(resolved), art->link_unit_path);
    } else {
        status = SparkJoinPath(library_root, art->link_unit_path, resolved, sizeof(resolved));
    }
    if (status != SPARK_STATUS_OK) return status;
    if (SparkSha256File(resolved, actual_hash) != SPARK_STATUS_OK) {
        SparkSetError(err->buf, err->cap, "validated module link unit '%s' is missing", resolved);
        SPARK_FAIL(SPARK_STATUS_IO_ERROR);
    }
    if (strcmp(actual_hash, art->artifact_sha256) != 0) {
        SparkSetError(err->buf, err->cap, "validated module link-unit hash mismatch for '%s'", module_id);
        SPARK_FAIL(SPARK_STATUS_HASH_MISMATCH);
    }
    if (ml_detect_unit_kind(resolved, &actual_kind, err) != SPARK_STATUS_OK ||
        actual_kind != art->link_unit_kind) {
        SparkSetError(err->buf, err->cap, "validated module link-unit kind mismatch for '%s'", module_id);
        SPARK_FAIL(SPARK_STATUS_HASH_MISMATCH);
    }
    return SparkCopyString(art->link_unit_path, sizeof(art->link_unit_path), resolved);
}

SparkStatus SparkResolveValidatedModule(const char *library_root, const char *module_id,
    const char *target, SparkModuleArtifact *artifact, char *error_buffer, uint32_t error_buffer_bytes)
{
    char id_key[SPARK_SHA256_HEX_BYTES];
    char active_dir[SPARK_MODULE_PATH_BYTES];
    char rec_name[SPARK_MODULE_PATH_BYTES];
    char rec_path[SPARK_MODULE_PATH_BYTES];
    MlErr err = {error_buffer, error_buffer_bytes};
    SparkStatus status;

    if (library_root == 0 || module_id == 0 || target == 0 || artifact == 0) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    if (error_buffer != 0 && error_buffer_bytes != 0u) error_buffer[0] = '\0';
    status = ml_identity_key(module_id, target, id_key);
    if (status != SPARK_STATUS_OK) return status;
    if (SparkJoinPath(library_root, "active", active_dir, sizeof(active_dir)) != SPARK_STATUS_OK ||
        (int32_t)snprintf(rec_name, sizeof(rec_name), "%s.json", id_key) >= (int32_t)sizeof(rec_name) ||
        SparkJoinPath(active_dir, rec_name, rec_path, sizeof(rec_path)) != SPARK_STATUS_OK) {
        SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
    }
    if (!SparkPathExists(rec_path)) {
        SparkSetError(err.buf, err.cap,
            "validated module '%s' for target '%s' is not in the library", module_id, target);
        SPARK_FAIL(SPARK_STATUS_MODULE_NOT_VALIDATED);
    }
    status = SparkLoadModuleArtifactRecord(rec_path, artifact, err.buf, err.cap);
    if (status != SPARK_STATUS_OK) return status;
    if (strcmp(artifact->module_id, module_id) != 0 || strcmp(artifact->target, target) != 0) {
        SparkSetError(err.buf, err.cap, "active module record identity mismatch");
        SparkModuleArtifactReset(artifact);
        SPARK_FAIL(SPARK_STATUS_HASH_MISMATCH);
    }
    status = ml_resolve_unit(library_root, module_id, artifact, &err);
    if (status != SPARK_STATUS_OK) SparkModuleArtifactReset(artifact);
    return status;
}
