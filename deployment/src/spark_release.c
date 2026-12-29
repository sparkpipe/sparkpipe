#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif

#include "spark_release_confinement.h"

static uint32_t rel_selector_from_text(const char *text) {
    if (text == 0 || strcmp(text, "all") == 0) {
        return SPARK_RELEASE_NODE_SELECTOR_ALL;
    }
    if (strcmp(text, "spark0") == 0 || strcmp(text, "gateway") == 0) {
        return SPARK_RELEASE_NODE_SELECTOR_SPARK0;
    }
    if (strcmp(text, "rank") == 0 || strcmp(text, "ranks") == 0 || strcmp(text, "ring_rank") == 0) {
        return SPARK_RELEASE_NODE_SELECTOR_RANK;
    }
    if (strcmp(text, "host") == 0 || strcmp(text, "hosts") == 0) {
        return SPARK_RELEASE_NODE_SELECTOR_EXPLICIT_HOST;
    }
    if (strcmp(text, "disabled") == 0) {
        return SPARK_RELEASE_NODE_SELECTOR_DISABLED;
    }
    return UINT32_MAX;
}

static SparkStatus rel_parse_str_array(const SparkJsonDocument *doc, int32_t arr_idx,
    uint32_t max_count, uint32_t *count_out, char strings[][SPARK_RELEASE_MAX_STRING_BYTES]) {
    uint32_t count;
    uint32_t idx;
    if (count_out == 0 || strings == 0) {
        return SPARK_STATUS_INVALID_ARGUMENT;
    }
    *count_out = 0u;
    if (arr_idx < 0) {
        return SPARK_STATUS_OK;
    }
    if (!SparkJsonTokenIsType(doc, arr_idx, SPARK_JSON_TOKEN_ARRAY)) {
        return SPARK_STATUS_SCHEMA_ERROR;
    }
    count = SparkJsonGetArrayElementCount(doc, arr_idx);
    if (count > max_count) {
        return SPARK_STATUS_CAPACITY_EXCEEDED;
    }
    for (idx = 0u; idx < count; ++idx) {
        int32_t elem_idx = SparkJsonGetArrayElement(doc, arr_idx, idx);
        SparkStatus st = rel_copy_json_str(doc, elem_idx, strings[idx], SPARK_RELEASE_MAX_STRING_BYTES);
        if (st != SPARK_STATUS_OK) {
            return st;
        }
    }
    *count_out = count;
    return SPARK_STATUS_OK;
}

static SparkStatus rel_parse_file(const SparkJsonDocument *doc, int32_t tok_idx, SparkReleaseFile *file) {
    SparkStatus st;
    if (!SparkJsonTokenIsType(doc, tok_idx, SPARK_JSON_TOKEN_OBJECT) || file == 0) {
        return SPARK_STATUS_SCHEMA_ERROR;
    }
    memset(file, 0, sizeof(*file));
    st = rel_opt_str(doc, tok_idx, "path", file->path, sizeof(file->path));
    if (st != SPARK_STATUS_OK || file->path[0] == '\0') {
        return st == SPARK_STATUS_OK ? SPARK_STATUS_SCHEMA_ERROR : st;
    }
    st = rel_opt_str(doc, tok_idx, "sha256", file->sha256, sizeof(file->sha256));
    if (st == SPARK_STATUS_OK && SparkJsonFindObjectMember(doc, tok_idx, "bytes") >= 0) {
        file->flags |= SPARK_RELEASE_FILE_FLAG_HAS_BYTES;
        st = rel_opt_wide(doc, tok_idx, "bytes", 0u, &file->bytes);
    }
    if (st == SPARK_STATUS_OK) {
        st = rel_opt_flag(doc, tok_idx, "executable", SPARK_RELEASE_FILE_FLAG_EXECUTABLE, &file->flags);
    }
    if (st == SPARK_STATUS_OK) {
        st = rel_opt_flag(doc, tok_idx, "common", SPARK_RELEASE_FILE_FLAG_COMMON, &file->flags);
    }
    if (st == SPARK_STATUS_OK) {
        st = rel_opt_flag(doc, tok_idx, "rank_local", SPARK_RELEASE_FILE_FLAG_RANK_LOCAL, &file->flags);
    }
    if (st == SPARK_STATUS_OK) {
        st = rel_opt_flag(doc, tok_idx, "cuda_pack", SPARK_RELEASE_FILE_FLAG_CUDA_PACK, &file->flags);
    }
    if (st == SPARK_STATUS_OK) {
        st = rel_opt_flag(doc, tok_idx, "restart_on_change", SPARK_RELEASE_FILE_FLAG_RESTART_ON_CHANGE, &file->flags);
    }
    if (st == SPARK_STATUS_OK) {
        st = rel_opt_flag(doc, tok_idx, "resident_reload_boundary",
            SPARK_RELEASE_FILE_FLAG_RESIDENT_RELOAD_BOUNDARY, &file->flags);
    }
    return st;
}

static SparkStatus rel_parse_role_flags(const SparkJsonDocument *doc, int32_t tok_idx, uint32_t *flags) {
    bool val = false;
    SparkStatus st = rel_opt_bool(doc, tok_idx, "restart_on_update", true, &val);
    if (st == SPARK_STATUS_OK && val) {
        *flags |= SPARK_RELEASE_ROLE_FLAG_RESTART_ON_UPDATE;
    }
    if (st == SPARK_STATUS_OK) {
        st = rel_opt_bool(doc, tok_idx, "keep_alive", true, &val);
        if (st == SPARK_STATUS_OK && val) {
            *flags |= SPARK_RELEASE_ROLE_FLAG_KEEP_ALIVE;
        }
    }
    if (st == SPARK_STATUS_OK) {
        st = rel_opt_bool(doc, tok_idx, "allow_resident_pack_cache", false, &val);
        if (st == SPARK_STATUS_OK && val) {
            *flags |= SPARK_RELEASE_ROLE_FLAG_ALLOW_RESIDENT_PACK_CACHE;
        }
    }
    if (st == SPARK_STATUS_OK) {
        st = rel_opt_bool(doc, tok_idx, "require_exact_generation", true, &val);
        if (st == SPARK_STATUS_OK && val) {
            *flags |= SPARK_RELEASE_ROLE_FLAG_REQUIRE_EXACT_GENERATION;
        }
    }
    return st;
}

static SparkStatus rel_parse_role_lists(const SparkJsonDocument *doc, int32_t tok_idx, SparkReleaseRole *role) {
    SparkStatus st = rel_parse_str_array(doc, SparkJsonFindObjectMember(doc, tok_idx, "argv"),
        SPARK_RELEASE_MAX_ARGUMENTS, &role->argument_count, role->arguments);
    if (st == SPARK_STATUS_OK) {
        st = rel_parse_str_array(doc, SparkJsonFindObjectMember(doc, tok_idx, "env"),
            SPARK_RELEASE_MAX_ENVIRONMENT, &role->environment_count, role->environment);
    }
    if (st == SPARK_STATUS_OK) {
        st = rel_parse_str_array(doc, SparkJsonFindObjectMember(doc, tok_idx, "hosts"),
            SPARK_RELEASE_MAX_HOSTS, &role->explicit_host_count, role->explicit_hosts);
    }
    return st;
}

static SparkStatus rel_parse_role(const SparkJsonDocument *doc, int32_t tok_idx, SparkReleaseRole *role) {
    char sel_text[SPARK_RELEASE_MAX_STRING_BYTES];
    SparkStatus st;
    if (!SparkJsonTokenIsType(doc, tok_idx, SPARK_JSON_TOKEN_OBJECT) || role == 0) {
        return SPARK_STATUS_SCHEMA_ERROR;
    }
    memset(role, 0, sizeof(*role));
    st = rel_opt_str(doc, tok_idx, "name", role->name, sizeof(role->name));
    if (st != SPARK_STATUS_OK || role->name[0] == '\0') {
        return st == SPARK_STATUS_OK ? SPARK_STATUS_SCHEMA_ERROR : st;
    }
    st = rel_opt_str(doc, tok_idx, "command", role->command, sizeof(role->command));
    if (st != SPARK_STATUS_OK || role->command[0] == '\0') {
        return st == SPARK_STATUS_OK ? SPARK_STATUS_SCHEMA_ERROR : st;
    }
    st = rel_opt_str_def(doc, tok_idx, "selector", "all", sel_text);
    if (st != SPARK_STATUS_OK) {
        return st;
    }
    role->selector = rel_selector_from_text(sel_text);
    if (role->selector == UINT32_MAX) {
        return SPARK_STATUS_SCHEMA_ERROR;
    }
    st = rel_opt_str_def(doc, tok_idx, "pid_file", "{state_root}/run/{role}.pid", role->pid_file);
    if (st == SPARK_STATUS_OK) {
        st = rel_opt_str_def(doc, tok_idx, "readiness_file", "{state_root}/run/{role}.ready", role->readiness_file);
    }
    if (st == SPARK_STATUS_OK) {
        st = rel_parse_role_flags(doc, tok_idx, &role->flags);
    }
    return st == SPARK_STATUS_OK ? rel_parse_role_lists(doc, tok_idx, role) : st;
}

void SparkReleaseManifestInitialize(SparkReleaseManifest *manifest) {
    if (manifest == 0) {
        return;
    }
    memset(manifest, 0, sizeof(*manifest));
    manifest->abi_version = SPARK_RELEASE_ABI_VERSION;
    manifest->descriptor_bytes = SPARK_RELEASE_DESCRIPTOR_BYTES;
    manifest->schema_version = 1u;
    manifest->rank_count = 13u;
    manifest->poll_interval_ms = SPARK_RELEASE_DEFAULT_POLL_INTERVAL_MS;
    manifest->stop_grace_ms = SPARK_RELEASE_DEFAULT_STOP_GRACE_MS;
}

void SparkReleaseNodeIdentityInitialize(SparkReleaseNodeIdentity *identity) {
    if (identity == 0) {
        return;
    }
    memset(identity, 0, sizeof(*identity));
    identity->rank_count = 13u;
}

void SparkReleaseResolvedRoleInitialize(SparkReleaseResolvedRole *resolved_role) {
    if (resolved_role == 0) {
        return;
    }
    memset(resolved_role, 0, sizeof(*resolved_role));
}

void SparkReleaseSyncResultInitialize(SparkReleaseSyncResult *result) {
    if (result == 0) {
        return;
    }
    memset(result, 0, sizeof(*result));
}

static SparkStatus rel_parse_manifest_header(const SparkJsonDocument *doc, int32_t root,
    SparkReleaseManifest *manifest) {
    SparkStatus st = rel_opt_word(doc, root, "schema_version", 1u, &manifest->schema_version);
    if (st == SPARK_STATUS_OK) {
        st = rel_opt_wide(doc, root, "generation", 0u, &manifest->generation);
    }
    if (st == SPARK_STATUS_OK) {
        st = rel_opt_str(doc, root, "release_id", manifest->release_id, sizeof(manifest->release_id));
    }
    if (st == SPARK_STATUS_OK) {
        st = rel_opt_str(doc, root, "git_commit", manifest->git_commit, sizeof(manifest->git_commit));
    }
    if (st == SPARK_STATUS_OK) {
        st = rel_copy_json_str(doc, SparkJsonFindObjectMember(doc, root, "install_root"),
            manifest->install_root, sizeof(manifest->install_root));
    }
    if (st == SPARK_STATUS_OK) {
        st = rel_copy_json_str(doc, SparkJsonFindObjectMember(doc, root, "state_root"),
            manifest->state_root, sizeof(manifest->state_root));
    }
    if (st == SPARK_STATUS_OK) {
        st = rel_opt_word(doc, root, "rank_count", 13u, &manifest->rank_count);
    }
    if (st == SPARK_STATUS_OK) {
        st = rel_opt_word(doc, root, "max_active_sequence_count", 1024u, &manifest->max_active_sequence_count);
    }
    if (st == SPARK_STATUS_OK) {
        st = rel_opt_word(doc, root, "poll_interval_ms", SPARK_RELEASE_DEFAULT_POLL_INTERVAL_MS,
            &manifest->poll_interval_ms);
    }
    if (st == SPARK_STATUS_OK) {
        st = rel_opt_word(doc, root, "stop_grace_ms", SPARK_RELEASE_DEFAULT_STOP_GRACE_MS, &manifest->stop_grace_ms);
    }
    return st;
}

static SparkStatus rel_parse_manifest_arrays(const SparkJsonDocument *doc, int32_t root,
    SparkReleaseManifest *manifest) {
    int32_t files_tok = SparkJsonFindObjectMember(doc, root, "files");
    int32_t roles_tok = SparkJsonFindObjectMember(doc, root, "roles");
    uint32_t count;
    uint32_t idx;
    if (!SparkJsonTokenIsType(doc, files_tok, SPARK_JSON_TOKEN_ARRAY) ||
        !SparkJsonTokenIsType(doc, roles_tok, SPARK_JSON_TOKEN_ARRAY)) {
        return SPARK_STATUS_SCHEMA_ERROR;
    }
    count = SparkJsonGetArrayElementCount(doc, files_tok);
    if (count > SPARK_RELEASE_MAX_FILES) {
        return SPARK_STATUS_CAPACITY_EXCEEDED;
    }
    manifest->file_count = count;
    for (idx = 0u; idx < count; ++idx) {
        SparkStatus st = rel_parse_file(doc, SparkJsonGetArrayElement(doc, files_tok, idx), &manifest->files[idx]);
        if (st != SPARK_STATUS_OK) {
            return st;
        }
    }
    count = SparkJsonGetArrayElementCount(doc, roles_tok);
    if (count > SPARK_RELEASE_MAX_ROLES) {
        return SPARK_STATUS_CAPACITY_EXCEEDED;
    }
    manifest->role_count = count;
    for (idx = 0u; idx < count; ++idx) {
        SparkStatus st = rel_parse_role(doc, SparkJsonGetArrayElement(doc, roles_tok, idx), &manifest->roles[idx]);
        if (st != SPARK_STATUS_OK) {
            return st;
        }
    }
    return SPARK_STATUS_OK;
}

SparkStatus SparkReleaseManifestParseText(const char *text, uint32_t text_bytes, SparkReleaseManifest *manifest) {
    SparkJsonDocument doc;
    SparkStatus st;
    int32_t root;
    if (text == 0 || manifest == 0) {
        return SPARK_STATUS_INVALID_ARGUMENT;
    }
    SparkReleaseManifestInitialize(manifest);
    SparkJsonDocumentReset(&doc);
    st = SparkJsonParseText(text, text_bytes, &doc);
    if (st != SPARK_STATUS_OK) {
        return st;
    }
    root = SparkJsonGetRootToken(&doc);
    if (!SparkJsonTokenIsType(&doc, root, SPARK_JSON_TOKEN_OBJECT)) {
        SparkJsonDocumentDestroy(&doc);
        return SPARK_STATUS_SCHEMA_ERROR;
    }
    st = rel_parse_manifest_header(&doc, root, manifest);
    if (st == SPARK_STATUS_OK) {
        st = rel_parse_manifest_arrays(&doc, root, manifest);
    }
    if (st == SPARK_STATUS_OK) {
        st = SparkReleaseManifestValidate(manifest);
    }
    SparkJsonDocumentDestroy(&doc);
    return st;
}

SparkStatus SparkReleaseManifestLoadFile(const char *path, SparkReleaseManifest *manifest) {
    RelMappedText mapped;
    SparkStatus st;
    if (path == 0 || manifest == 0) {
        return SPARK_STATUS_INVALID_ARGUMENT;
    }
    st = rel_map_file_ro(path, &mapped);
    if (st != SPARK_STATUS_OK) {
        return st;
    }
    st = SparkReleaseManifestParseText(mapped.data, mapped.text_bytes, manifest);
    rel_unmap_file_ro(&mapped);
    return st;
}

static bool rel_path_is_safe(const char *path) {
    return path != 0 && path[0] != '/' && !rel_has_dotdot_seg(path);
}

static bool rel_role_hosts_valid(const SparkReleaseRole *role) {
    uint32_t idx;
    if (role->selector == SPARK_RELEASE_NODE_SELECTOR_EXPLICIT_HOST && role->explicit_host_count == 0u) {
        return false;
    }
    for (idx = 0u; idx < role->explicit_host_count; ++idx) {
        if (!rel_token_is_safe(role->explicit_hosts[idx], false)) {
            return false;
        }
    }
    return true;
}

static bool rel_role_is_valid(const SparkReleaseRole *role) {
    if (!rel_token_is_safe(role->name, false) || role->command[0] == '\0') {
        return false;
    }
    if (role->selector == SPARK_RELEASE_NODE_SELECTOR_DISABLED || !rel_role_hosts_valid(role)) {
        return false;
    }
    if (rel_has_dotdot_seg(role->command)) {
        return false;
    }
    if (role->pid_file[0] == '\0' || rel_has_dotdot_seg(role->pid_file)) {
        return false;
    }
    return role->readiness_file[0] == '\0' || !rel_has_dotdot_seg(role->readiness_file);
}

static bool rel_manifest_meta_valid(const SparkReleaseManifest *m) {
    if (m == 0 || m->schema_version != 1u || m->file_count == 0u || m->role_count == 0u) {
        return false;
    }
    if (m->rank_count == 0u || m->poll_interval_ms == 0u) {
        return false;
    }
    if (m->release_id[0] != '\0' && !rel_token_is_safe(m->release_id, false)) {
        return false;
    }
    if (m->install_root[0] == '\0' || rel_has_dotdot_seg(m->install_root)) {
        return false;
    }
    return m->state_root[0] != '\0' && !rel_has_dotdot_seg(m->state_root);
}

static bool rel_resolved_list_clean(const char items[][SPARK_RELEASE_MAX_PATH_BYTES], uint32_t count) {
    uint32_t idx;
    for (idx = 0u; idx < count; ++idx) {
        size_t n = strlen(items[idx]);
        if (strstr(items[idx], "../") != 0 || strcmp(items[idx], "..") == 0) {
            return false;
        }
        if (n >= 3u && strcmp(items[idx] + n - 3u, "/..") == 0) {
            return false;
        }
    }
    return true;
}

static SparkStatus rel_validate_role_on_node(const SparkReleaseManifest *manifest, const SparkReleaseRole *role,
    const char *host, uint32_t rank) {
    SparkReleaseNodeIdentity id;
    SparkReleaseResolvedRole resolved;
    SparkStatus st;
    SparkReleaseNodeIdentityInitialize(&id);
    SparkCopyString(id.host, sizeof(id.host), host);
    id.rank = rank;
    id.rank_is_set = 1u;
    id.rank_count = manifest->rank_count;
    st = SparkReleaseResolveRole(manifest, &id, role, &resolved);
    if (st != SPARK_STATUS_OK) {
        return SPARK_STATUS_SCHEMA_ERROR;
    }
    if (!rel_resolved_list_clean(resolved.arguments, resolved.argument_count) ||
        !rel_resolved_list_clean(resolved.environment, resolved.environment_count)) {
        return SPARK_STATUS_SCHEMA_ERROR;
    }
    return SPARK_STATUS_OK;
}

static SparkStatus rel_validate_role_all_nodes(const SparkReleaseManifest *manifest, const SparkReleaseRole *role) {
    uint32_t h;
    uint32_t last_rank = manifest->rank_count > 1u ? manifest->rank_count - 1u : 0u;
    if (!rel_role_is_valid(role)) {
        return SPARK_STATUS_SCHEMA_ERROR;
    }
    if (rel_validate_role_on_node(manifest, role, "spark0", 0u) != SPARK_STATUS_OK ||
        rel_validate_role_on_node(manifest, role, "spark1", last_rank) != SPARK_STATUS_OK) {
        return SPARK_STATUS_SCHEMA_ERROR;
    }
    for (h = 0u; h < role->explicit_host_count; ++h) {
        if (rel_validate_role_on_node(manifest, role, role->explicit_hosts[h], 0u) != SPARK_STATUS_OK) {
            return SPARK_STATUS_SCHEMA_ERROR;
        }
    }
    return SPARK_STATUS_OK;
}

SparkStatus SparkReleaseManifestValidate(const SparkReleaseManifest *manifest) {
    uint32_t idx;
    if (!rel_manifest_meta_valid(manifest)) {
        return SPARK_STATUS_SCHEMA_ERROR;
    }
    for (idx = 0u; idx < manifest->file_count; ++idx) {
        const SparkReleaseFile *f = &manifest->files[idx];
        if (!rel_path_is_safe(f->path) || !SparkSha256HexIsValid(f->sha256)) {
            return SPARK_STATUS_SCHEMA_ERROR;
        }
    }
    for (idx = 0u; idx < manifest->role_count; ++idx) {
        if (rel_validate_role_all_nodes(manifest, &manifest->roles[idx]) != SPARK_STATUS_OK) {
            return SPARK_STATUS_SCHEMA_ERROR;
        }
    }
    return SPARK_STATUS_OK;
}

static bool rel_role_matches_node(const SparkReleaseRole *role, const SparkReleaseNodeIdentity *id) {
    uint32_t idx;
    if (role == 0 || id == 0) {
        return false;
    }
    if (role->selector == SPARK_RELEASE_NODE_SELECTOR_ALL) {
        return true;
    }
    if (role->selector == SPARK_RELEASE_NODE_SELECTOR_SPARK0) {
        return strcmp(id->host, "spark0") == 0 || (id->rank_is_set != 0u && id->rank == 0u);
    }
    if (role->selector == SPARK_RELEASE_NODE_SELECTOR_RANK) {
        return id->rank_is_set != 0u;
    }
    if (role->selector == SPARK_RELEASE_NODE_SELECTOR_EXPLICIT_HOST) {
        for (idx = 0u; idx < role->explicit_host_count; ++idx) {
            if (strcmp(role->explicit_hosts[idx], id->host) == 0) {
                return true;
            }
        }
    }
    return false;
}

SparkStatus SparkReleaseFindNodeRole(const SparkReleaseManifest *manifest,
    const SparkReleaseNodeIdentity *identity, const char *preferred_role_name, const SparkReleaseRole **role_out) {
    uint32_t idx;
    bool has_pref = preferred_role_name != 0 && preferred_role_name[0] != '\0';
    if (manifest == 0 || identity == 0 || role_out == 0) {
        return SPARK_STATUS_INVALID_ARGUMENT;
    }
    *role_out = 0;
    for (idx = 0u; idx < manifest->role_count; ++idx) {
        const SparkReleaseRole *role = &manifest->roles[idx];
        if (has_pref && strcmp(role->name, preferred_role_name) != 0) {
            continue;
        }
        if (rel_role_matches_node(role, identity)) {
            *role_out = role;
            return SPARK_STATUS_OK;
        }
    }
    return SPARK_STATUS_NOT_FOUND;
}

static SparkStatus rel_expand_canon_root(const char *tmpl, const RelExpandCtx *ctx, char *dst, uint32_t cap) {
    char raw[SPARK_RELEASE_MAX_PATH_BYTES];
    SparkStatus st;
    if (tmpl == 0 || tmpl[0] == '\0' || rel_has_dotdot_seg(tmpl)) {
        return SPARK_STATUS_SCHEMA_ERROR;
    }
    st = rel_expand_ctx(tmpl, ctx, raw, sizeof(raw));
    if (st != SPARK_STATUS_OK) {
        return st;
    }
    return rel_canonicalize_path(raw, dst, cap);
}

static SparkStatus rel_resolve_cmd_path(const RelExpandCtx *ctx, const char *canon_install, char *dst, uint32_t cap) {
    char expanded[SPARK_RELEASE_MAX_PATH_BYTES];
    char joined[SPARK_RELEASE_MAX_PATH_BYTES];
    SparkStatus st;
    if (rel_has_dotdot_seg(ctx->role->command)) {
        return SPARK_STATUS_SCHEMA_ERROR;
    }
    st = rel_expand_ctx(ctx->role->command, ctx, expanded, sizeof(expanded));
    if (st != SPARK_STATUS_OK) {
        return st;
    }
    if (expanded[0] == '/') {
        st = rel_canonicalize_path(expanded, dst, cap);
    } else {
        st = rel_join_two(canon_install, expanded, joined, sizeof(joined));
        if (st == SPARK_STATUS_OK) {
            st = rel_canonicalize_path(joined, dst, cap);
        }
    }
    if (st != SPARK_STATUS_OK) {
        return st;
    }
    return rel_path_within_root(dst, canon_install) ? SPARK_STATUS_OK : SPARK_STATUS_SCHEMA_ERROR;
}

static SparkStatus rel_resolve_state_file(const char *tmpl, const RelExpandCtx *ctx, const char *canon_state,
    const char *canon_install, char *dst) {
    char expanded[SPARK_RELEASE_MAX_PATH_BYTES];
    SparkStatus st;
    if (tmpl[0] == '\0') {
        dst[0] = '\0';
        return SPARK_STATUS_OK;
    }
    if (rel_has_dotdot_seg(tmpl)) {
        return SPARK_STATUS_SCHEMA_ERROR;
    }
    st = rel_expand_ctx(tmpl, ctx, expanded, sizeof(expanded));
    if (st == SPARK_STATUS_OK) {
        st = rel_canonicalize_path(expanded, dst, SPARK_RELEASE_MAX_PATH_BYTES);
    }
    if (st != SPARK_STATUS_OK) {
        return st;
    }
    if (canon_state[0] != '\0' && rel_path_within_root(dst, canon_state)) {
        return SPARK_STATUS_OK;
    }
    return rel_path_within_root(dst, canon_install) ? SPARK_STATUS_OK : SPARK_STATUS_SCHEMA_ERROR;
}

SparkStatus SparkReleaseResolveInstallRoot(const SparkReleaseManifest *manifest,
    const SparkReleaseNodeIdentity *identity, char *install_root, uint32_t install_root_bytes) {
    RelExpandCtx ctx;
    if (manifest == 0 || identity == 0 || install_root == 0 || install_root_bytes == 0u) {
        return SPARK_STATUS_INVALID_ARGUMENT;
    }
    if (!rel_token_is_safe(identity->host, false)) {
        return SPARK_STATUS_SCHEMA_ERROR;
    }
    if (manifest->release_id[0] != '\0' && !rel_token_is_safe(manifest->release_id, false)) {
        return SPARK_STATUS_SCHEMA_ERROR;
    }
    ctx.manifest = manifest;
    ctx.identity = identity;
    ctx.role = 0;
    ctx.depth = 0u;
    return rel_expand_canon_root(manifest->install_root, &ctx, install_root, install_root_bytes);
}

static SparkStatus rel_expand_role_lists(const RelExpandCtx *ctx, const SparkReleaseRole *role,
    SparkReleaseResolvedRole *resolved_role) {
    uint32_t idx;
    resolved_role->argument_count = role->argument_count;
    for (idx = 0u; idx < role->argument_count; ++idx) {
        SparkStatus st = rel_expand_ctx(role->arguments[idx], ctx, resolved_role->arguments[idx],
            sizeof(resolved_role->arguments[idx]));
        if (st != SPARK_STATUS_OK) {
            return st;
        }
    }
    resolved_role->environment_count = role->environment_count;
    for (idx = 0u; idx < role->environment_count; ++idx) {
        SparkStatus st = rel_expand_ctx(role->environment[idx], ctx, resolved_role->environment[idx],
            sizeof(resolved_role->environment[idx]));
        if (st != SPARK_STATUS_OK) {
            return st;
        }
    }
    return SPARK_STATUS_OK;
}

SparkStatus SparkReleaseResolveRole(const SparkReleaseManifest *manifest, const SparkReleaseNodeIdentity *identity,
    const SparkReleaseRole *role, SparkReleaseResolvedRole *resolved_role) {
    RelExpandCtx ctx;
    char canon_install[SPARK_RELEASE_MAX_PATH_BYTES];
    char canon_state[SPARK_RELEASE_MAX_PATH_BYTES];
    SparkStatus st;
    if (manifest == 0 || identity == 0 || role == 0 || resolved_role == 0) {
        return SPARK_STATUS_INVALID_ARGUMENT;
    }
    if (!rel_token_is_safe(identity->host, false) || !rel_token_is_safe(role->name, true)) {
        return SPARK_STATUS_SCHEMA_ERROR;
    }
    if (manifest->release_id[0] != '\0' && !rel_token_is_safe(manifest->release_id, false)) {
        return SPARK_STATUS_SCHEMA_ERROR;
    }
    SparkReleaseResolvedRoleInitialize(resolved_role);
    resolved_role->role = role;
    ctx.manifest = manifest;
    ctx.identity = identity;
    ctx.role = role;
    ctx.depth = 0u;
    st = rel_expand_canon_root(manifest->install_root, &ctx, canon_install, sizeof(canon_install));
    if (st != SPARK_STATUS_OK) {
        return st;
    }
    canon_state[0] = '\0';
    if (manifest->state_root[0] != '\0') {
        st = rel_expand_canon_root(manifest->state_root, &ctx, canon_state, sizeof(canon_state));
        if (st != SPARK_STATUS_OK) {
            return st;
        }
    }
    st = rel_resolve_cmd_path(&ctx, canon_install, resolved_role->command, sizeof(resolved_role->command));
    if (st != SPARK_STATUS_OK) {
        return st;
    }
    st = rel_expand_role_lists(&ctx, role, resolved_role);
    if (st != SPARK_STATUS_OK) {
        return st;
    }
    st = rel_resolve_state_file(role->pid_file, &ctx, canon_state, canon_install, resolved_role->pid_file);
    if (st != SPARK_STATUS_OK) {
        return st;
    }
    return rel_resolve_state_file(role->readiness_file, &ctx, canon_state, canon_install,
        resolved_role->readiness_file);
}

SparkStatus SparkReleaseEnsureParentDirectory(const char *path) {
    char parent_path[SPARK_RELEASE_MAX_PATH_BYTES];
    char *slash;
    if (path == 0 || strlen(path) >= sizeof(parent_path)) {
        return SPARK_STATUS_INVALID_ARGUMENT;
    }
    SparkCopyString(parent_path, sizeof(parent_path), path);
    slash = strrchr(parent_path, '/');
    if (slash == 0) {
        return SPARK_STATUS_OK;
    }
    *slash = '\0';
    return parent_path[0] == '\0' ? SPARK_STATUS_OK : SparkCreateDirectories(parent_path);
}

static SparkStatus rel_resolve_sync_root(const SparkReleaseManifest *manifest, const char *override_dir,
    char *install_root, uint32_t cap) {
    SparkReleaseNodeIdentity local_id;
    char *dot;
    if (override_dir != 0 && override_dir[0] != '\0') {
        return rel_copy_field(install_root, cap, override_dir);
    }
    SparkReleaseNodeIdentityInitialize(&local_id);
    local_id.rank_count = manifest->rank_count;
    if (gethostname(local_id.host, sizeof(local_id.host) - 1u) != 0 || local_id.host[0] == '\0') {
        SparkCopyString(local_id.host, sizeof(local_id.host), "localhost");
    }
    local_id.host[sizeof(local_id.host) - 1u] = '\0';
    dot = strchr(local_id.host, '.');
    if (dot != 0 && dot != local_id.host) {
        *dot = '\0';
    }
    return SparkReleaseResolveInstallRoot(manifest, &local_id, install_root, cap);
}

typedef struct RelStagePaths {
    const char *rel_dir;
    const char *inst_root;
    const char *stage_dir;
} RelStagePaths;

static void rel_record_file_flags(const SparkReleaseFile *file, uint32_t changed,
    uint32_t *boundary_changed, SparkReleaseSyncResult *result) {
    uint32_t rflags = SPARK_RELEASE_FILE_FLAG_RESTART_ON_CHANGE |
        SPARK_RELEASE_FILE_FLAG_RESIDENT_RELOAD_BOUNDARY | SPARK_RELEASE_FILE_FLAG_EXECUTABLE;
    if ((file->flags & SPARK_RELEASE_FILE_FLAG_CUDA_PACK) != 0u) {
        result->cuda_pack_file_count += 1u;
    }
    if ((file->flags & rflags) != 0u && changed != 0u) {
        result->action_flags |= SPARK_RELEASE_ACTION_FLAG_RESTART_REQUIRED;
    }
    if ((file->flags & SPARK_RELEASE_FILE_FLAG_RESIDENT_RELOAD_BOUNDARY) != 0u && changed != 0u) {
        *boundary_changed = 1u;
    }
    if ((file->flags & SPARK_RELEASE_FILE_FLAG_RESIDENT_RELOAD_BOUNDARY) == 0u &&
        (file->flags & SPARK_RELEASE_FILE_FLAG_CUDA_PACK) != 0u) {
        result->action_flags |= SPARK_RELEASE_ACTION_FLAG_RESIDENT_CACHE_REUSE_ALLOWED;
    }
    result->verified_file_count += 1u;
}

static SparkStatus rel_finalize_staged_mode(const SparkReleaseFile *file, const char *dst_path,
    uint32_t changed, uint32_t *boundary_changed, SparkReleaseSyncResult *result) {
    bool is_exec = (file->flags & SPARK_RELEASE_FILE_FLAG_EXECUTABLE) != 0u;
    if (chmod(dst_path, is_exec ? 0555 : 0444) != 0) {
        return SPARK_STATUS_IO_ERROR;
    }
    if (is_exec) {
        result->executable_file_count += 1u;
    }
    rel_record_file_flags(file, changed, boundary_changed, result);
    return SPARK_STATUS_OK;
}

static SparkStatus rel_stage_single_file(const SparkReleaseFile *file, const RelStagePaths *paths,
    uint32_t *boundary_changed, SparkReleaseSyncResult *result) {
    char src_path[SPARK_RELEASE_MAX_PATH_BYTES];
    char live_path[SPARK_RELEASE_MAX_PATH_BYTES];
    char dst_path[SPARK_RELEASE_MAX_PATH_BYTES];
    uint32_t changed = 1u;
    SparkStatus st = rel_join_two(paths->rel_dir, file->path, src_path, sizeof(src_path));
    if (st == SPARK_STATUS_OK) {
        st = rel_join_two(paths->inst_root, file->path, live_path, sizeof(live_path));
    }
    if (st == SPARK_STATUS_OK) {
        st = rel_join_two(paths->stage_dir, file->path, dst_path, sizeof(dst_path));
    }
    if (st == SPARK_STATUS_OK) {
        st = SparkReleaseEnsureParentDirectory(dst_path);
    }
    if (st != SPARK_STATUS_OK) {
        return st;
    }
    if (rel_verify_file_digest(live_path, file) == SPARK_STATUS_OK) {
        changed = 0u;
    }
    if (changed == 0u) {
        if (link(live_path, dst_path) != 0) {
            st = rel_stream_copy_atomic(src_path, dst_path);
        }
    } else {
        st = rel_stream_copy_atomic(src_path, dst_path);
        if (st == SPARK_STATUS_OK) {
            result->copied_file_count += 1u;
            result->changed_file_count += 1u;
            result->action_flags |= SPARK_RELEASE_ACTION_FLAG_FILES_CHANGED;
        }
    }
    if (st == SPARK_STATUS_OK) {
        st = rel_verify_file_digest(dst_path, file);
    }
    if (st != SPARK_STATUS_OK) {
        return st;
    }
    return rel_finalize_staged_mode(file, dst_path, changed, boundary_changed, result);
}

static SparkStatus rel_verify_all_sources(const SparkReleaseManifest *manifest, const char *rel_dir) {
    uint32_t idx;
    for (idx = 0u; idx < manifest->file_count; ++idx) {
        char src_path[SPARK_RELEASE_MAX_PATH_BYTES];
        SparkStatus st = rel_join_two(rel_dir, manifest->files[idx].path, src_path, sizeof(src_path));
        if (st == SPARK_STATUS_OK) {
            st = rel_verify_file_digest(src_path, &manifest->files[idx]);
        }
        if (st != SPARK_STATUS_OK) {
            return st;
        }
    }
    return SPARK_STATUS_OK;
}

SparkStatus SparkReleaseAbortStagedDirectory(const char *staged_directory) {
    if (staged_directory == 0 || staged_directory[0] == '\0') {
        return SPARK_STATUS_INVALID_ARGUMENT;
    }
    return SparkRemoveDirectoryTree(staged_directory);
}

SparkStatus SparkReleaseActivateStagedDirectory(const char *staged_directory, const char *install_directory) {
    char clean_inst[SPARK_RELEASE_MAX_PATH_BYTES];
    struct stat sst;
    struct stat ist;
    SparkStatus st;
    if (staged_directory == 0 || staged_directory[0] == '\0' || install_directory == 0) {
        return SPARK_STATUS_INVALID_ARGUMENT;
    }
    if (lstat(staged_directory, &sst) != 0 || S_ISLNK(sst.st_mode) || !S_ISDIR(sst.st_mode)) {
        return SPARK_STATUS_IO_ERROR;
    }
    st = rel_clean_dir_path(install_directory, clean_inst, sizeof(clean_inst));
    if (st != SPARK_STATUS_OK) {
        return st;
    }
    if (lstat(clean_inst, &ist) != 0) {
        if (errno != ENOENT) {
            return SPARK_STATUS_IO_ERROR;
        }
        return rename(staged_directory, clean_inst) == 0 ? SPARK_STATUS_OK : SPARK_STATUS_IO_ERROR;
    }
    if (S_ISLNK(ist.st_mode) || !S_ISDIR(ist.st_mode)) {
        return SPARK_STATUS_IO_ERROR;
    }
#if defined(__linux__) && defined(SYS_renameat2)
    if (syscall(SYS_renameat2, AT_FDCWD, staged_directory, AT_FDCWD, clean_inst, 2u) == 0) {
        (void)SparkRemoveDirectoryTree(staged_directory);
        return SPARK_STATUS_OK;
    }
#endif
    return rel_swap_dir_fallback(staged_directory, clean_inst);
}

static SparkStatus rel_stage_all_files(const SparkReleaseManifest *manifest, const RelStagePaths *paths,
    SparkReleaseSyncResult *result) {
    uint32_t idx;
    uint32_t boundary_changed = 0u;
    for (idx = 0u; idx < manifest->file_count; ++idx) {
        SparkStatus st = rel_stage_single_file(&manifest->files[idx], paths, &boundary_changed, result);
        if (st != SPARK_STATUS_OK) {
            return st;
        }
    }
    if (boundary_changed != 0u) {
        result->action_flags &= ~SPARK_RELEASE_ACTION_FLAG_RESIDENT_CACHE_REUSE_ALLOWED;
    }
    return SPARK_STATUS_OK;
}

SparkStatus SparkReleaseStageDirectory(const SparkReleaseManifest *manifest,
    const char *release_directory, const char *install_directory_override,
    char *staged_directory, SparkReleaseSyncResult *result) {
    char raw_inst[SPARK_RELEASE_MAX_PATH_BYTES];
    char clean_inst[SPARK_RELEASE_MAX_PATH_BYTES];
    char manifest_path[SPARK_RELEASE_MAX_PATH_BYTES];
    RelStagePaths paths;
    SparkStatus st;
    if (manifest == 0 || release_directory == 0 || staged_directory == 0 || result == 0) {
        return SPARK_STATUS_INVALID_ARGUMENT;
    }
    staged_directory[0] = '\0';
    SparkReleaseSyncResultInitialize(result);
    st = rel_join_two(release_directory, "sparkpipe.json", manifest_path, sizeof(manifest_path));
    if (st == SPARK_STATUS_OK && SparkPathExists(manifest_path)) {
        st = SparkSha256File(manifest_path, result->manifest_sha256);
    }
    if (st == SPARK_STATUS_OK) {
        st = rel_resolve_sync_root(manifest, install_directory_override, raw_inst, sizeof(raw_inst));
    }
    if (st == SPARK_STATUS_OK) {
        st = rel_clean_dir_path(raw_inst, clean_inst, sizeof(clean_inst));
    }
    if (st == SPARK_STATUS_OK) {
        st = rel_verify_all_sources(manifest, release_directory);
    }
    if (st == SPARK_STATUS_OK) {
        st = rel_create_stage_dir(clean_inst, manifest->generation, staged_directory, SPARK_RELEASE_MAX_PATH_BYTES);
    }
    if (st != SPARK_STATUS_OK) {
        return st;
    }
    paths.rel_dir = release_directory;
    paths.inst_root = clean_inst;
    paths.stage_dir = staged_directory;
    st = rel_stage_all_files(manifest, &paths, result);
    if (st != SPARK_STATUS_OK) {
        (void)SparkRemoveDirectoryTree(staged_directory);
        staged_directory[0] = '\0';
    }
    return st;
}

SparkStatus SparkReleaseSyncDirectory(const SparkReleaseManifest *manifest,
    const char *release_directory, const char *install_directory_override, SparkReleaseSyncResult *result) {
    char install_root[SPARK_RELEASE_MAX_PATH_BYTES];
    char stage_dir[SPARK_RELEASE_MAX_PATH_BYTES];
    SparkStatus st;
    if (manifest == 0 || release_directory == 0 || result == 0) {
        return SPARK_STATUS_INVALID_ARGUMENT;
    }
    st = rel_resolve_sync_root(manifest, install_directory_override, install_root, sizeof(install_root));
    if (st == SPARK_STATUS_OK) {
        st = SparkReleaseStageDirectory(manifest, release_directory, install_root, stage_dir, result);
    }
    if (st != SPARK_STATUS_OK) {
        return st;
    }
    st = SparkReleaseActivateStagedDirectory(stage_dir, install_root);
    if (st != SPARK_STATUS_OK) {
        (void)SparkReleaseAbortStagedDirectory(stage_dir);
    }
    return st;
}
SparkStatus SparkReleaseWriteExampleManifest(const char *path) {
    static const char kExampleManifest[] =
        "{\n"
        "  \"schema_version\": 1,\n"
        "  \"generation\": 1,\n"
        "  \"release_id\": \"model-resident-production-001\",\n"
        "  \"git_commit\": \"replace-with-main-hash\",\n"
        "  \"install_root\": \"/home/{host}/sparkdata/example.pp13\",\n"
        "  \"state_root\": \"/home/{host}/sparkdata/.layout/sparkpipe_state/example.pp13\",\n"
        "  \"rank_count\": 13,\n"
        "  \"max_active_sequence_count\": 512,\n"
        "  \"poll_interval_ms\": 1000,\n"
        "  \"stop_grace_ms\": 5000,\n"
        "  \"files\": [\n"
        "    {\n"
        "      \"path\": \"bin/sparkpipe_model_residentd\",\n"
        "      \"sha256\": \"0000000000000000000000000000000000000000000000000000000000000000\",\n"
        "      \"executable\": true,\n"
        "      \"resident_reload_boundary\": true\n"
        "    },\n"
        "    {\n"
        "      \"path\": \"bin/sparkpipe_release_manager\",\n"
        "      \"sha256\": \"0000000000000000000000000000000000000000000000000000000000000000\",\n"
        "      \"executable\": true\n"
        "    },\n"
        "    {\n"
        "      \"path\": \"lib/model_serving_adapter.so\",\n"
        "      \"sha256\": \"0000000000000000000000000000000000000000000000000000000000000000\",\n"
        "      \"resident_reload_boundary\": true\n"
        "    },\n"
        "    {\n"
        "      \"path\": \"lib/model_driver.so\",\n"
        "      \"sha256\": \"0000000000000000000000000000000000000000000000000000000000000000\",\n"
        "      \"resident_reload_boundary\": true\n"
        "    },\n"
        "    {\n"
        "      \"path\": \"lib/hidden_transport.so\",\n"
        "      \"sha256\": \"0000000000000000000000000000000000000000000000000000000000000000\"\n"
        "    },\n"
        "    {\n"
        "      \"path\": \"config/model_resident.json\",\n"
        "      \"sha256\": \"0000000000000000000000000000000000000000000000000000000000000000\",\n"
        "      \"restart_on_change\": true\n"
        "    }\n"
        "  ],\n"
        "  \"roles\": [\n"
        "    {\n"
        "      \"name\": \"model_resident\",\n"
        "      \"selector\": \"rank\",\n"
        "      \"command\": \"bin/sparkpipe_model_residentd\",\n"
        "      \"argv\": [\n"
        "        \"--deployment\",\n"
        "        \"{install_root}/config/model_resident.json\",\n"
        "        \"--rank-index\",\n"
        "        \"{rank}\"\n"
        "      ],\n"
        "      \"env\": [\n"
        "        \"LD_LIBRARY_PATH={install_root}/lib:{install_root}/lib/runtime_libs\"\n"
        "      ]\n"
        "    }\n"
        "  ]\n"
        "}\n";
    if (path == 0) {
        return SPARK_STATUS_INVALID_ARGUMENT;
    }
    return SparkWriteEntireFileAtomically(path, kExampleManifest, sizeof(kExampleManifest) - 1u);
}

SparkStatus SparkReleaseFormatCommand(const SparkReleaseResolvedRole *resolved_role,
    char *text, uint32_t text_bytes) {
    RelTextOut out;
    uint32_t idx;
    SparkStatus st;
    if (resolved_role == 0 || text == 0 || text_bytes == 0u) {
        return SPARK_STATUS_INVALID_ARGUMENT;
    }
    text[0] = '\0';
    out.dst = text;
    out.cap = text_bytes;
    out.off = 0u;
    st = rel_buf_put(&out, resolved_role->command);
    for (idx = 0u; st == SPARK_STATUS_OK && idx < resolved_role->argument_count; ++idx) {
        st = rel_buf_put(&out, " ");
        if (st == SPARK_STATUS_OK) {
            st = rel_buf_put(&out, resolved_role->arguments[idx]);
        }
    }
    return st;
}
