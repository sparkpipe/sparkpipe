#define _POSIX_C_SOURCE 200809L

#include "sparkpipe_cli_http.h"

typedef struct {
    uint8_t magic[SP_SKL2_MAGIC_LEN];
    uint32_t version;
    uint32_t header_bytes;
    char arch[SP_SKL2_ARCH_LEN];
    char primitive_name[SP_SKL2_NAME_LEN];
    char primitive_version[SP_SKL2_VER_LEN];
    uint8_t sha256[SP_SKL2_SHA256_BYTES];
    uint32_t kernel_count;
    uint32_t kernel_table_bytes;
    uint64_t manifest_bytes;
    uint64_t cubin_bytes;
} sp_skl2_header_t;

typedef struct {
    uint32_t state[8];
    uint64_t bit_len;
    uint8_t block[SP_SKL2_SHA256_BLOCK];
    size_t block_len;
} sp_sha256_t;

typedef struct {
    char token[SP_CLI_TOKEN_CAP];
    int32_t timeout_sec;
    bool allow_metrics;
    bool metrics;
    bool allow_force;
    bool force;
    bool allow_dir;
    const char *bundle_dir;
} sp_cli_opts_t;

static uint8_t g_cli_bundle_buf[SP_CLI_MAX_BUNDLE];

static int32_t read_file_into_buf(const char *path, void *dst, size_t max_bytes, size_t *len_out)
{
    struct stat st;
    FILE *fp = fopen(path, "rb");
    size_t nread;

    if (!fp) {
        fprintf(stderr, "sparkpipe_cli: cannot open %s: %s\n", path, strerror(errno));
        return -1;
    }
    if (fstat(fileno(fp), &st) != 0 || !S_ISREG(st.st_mode) ||
        st.st_size < 0 || (uint64_t)st.st_size > (uint64_t)max_bytes) {
        fclose(fp);
        return -2;
    }
    nread = fread(dst, sizeof(uint8_t), (size_t)st.st_size, fp);
    fclose(fp);
    if (nread != (size_t)st.st_size) {
        return -3;
    }
    *len_out = nread;
    return 0;
}

static int32_t scan_stage_pack_val(const char *json_path, const char *buf, size_t nread, size_t *pos)
{
    char val[4096];
    sp_json_tok_req_t vreq = {buf, nread, pos, val, sizeof(val), false};
    if (parse_json_str(&vreq) != 0 || val[0] == '\0') {
        fprintf(stderr, "sparkpipe_cli: stage_pack_path is not a non-empty string in %s\n", json_path);
        return 1;
    }
    printf("%s\n", val);
    return 0;
}

static void skip_cli_ws(const char *buf, size_t len, size_t *pos)
{
    while (*pos < len && isspace((uint8_t)buf[*pos])) {
        (*pos)++;
    }
}

static int32_t step_pack_key(const char *json_path, size_t nread, size_t *pos, int32_t *out_rc)
{
    char key[256];
    sp_json_tok_req_t kreq = {g_cli_raw_buf, nread, pos, key, sizeof(key), true};

    if (g_cli_raw_buf[*pos] != '"') {
        (*pos)++;
        return 0;
    }
    if (parse_json_str(&kreq) != 0) {
        fprintf(stderr, "sparkpipe_cli: malformed JSON string in %s\n", json_path);
        *out_rc = 1;
        return 1;
    }
    skip_cli_ws(g_cli_raw_buf, nread, pos);
    if (*pos >= nread || g_cli_raw_buf[*pos] != ':') {
        return 0;
    }
    (*pos)++;
    skip_cli_ws(g_cli_raw_buf, nread, pos);
    if (strcmp(key, "stage_pack_path") != 0) {
        return 0;
    }
    *out_rc = scan_stage_pack_val(json_path, g_cli_raw_buf, nread, pos);
    return 1;
}

static int32_t cmd_pack_path(const char *json_path)
{
    size_t nread = 0u;
    size_t pos = 0u;
    int32_t rrc = read_file_into_buf(json_path, g_cli_raw_buf, (size_t)SP_CLI_MAX_BODY, &nread);

    if (rrc != 0) {
        if (rrc != -1) {
            fprintf(stderr, "sparkpipe_cli: invalid file size for %s\n", json_path);
        }
        return 1;
    }
    g_cli_raw_buf[nread] = '\0';
    while (pos < nread) {
        int32_t out_rc = 1;
        if (step_pack_key(json_path, nread, &pos, &out_rc) != 0) {
            return out_rc;
        }
    }
    fprintf(stderr, "sparkpipe_cli: stage_pack_path not found in %s\n", json_path);
    return 1;
}

static uint32_t sp_rotr_word(uint32_t x, uint32_t n)
{
    return (x >> (n & 31u)) | (x << ((0u - n) & 31u));
}

static void sp_sha_schedule(const uint8_t block[SP_SKL2_SHA256_BLOCK], uint32_t w[64])
{
    for (uint32_t i = 0u; i < 16u; ++i) {
        size_t o = (size_t)i * sizeof(uint32_t);
        w[i] = ((uint32_t)block[o] << 24u) | ((uint32_t)block[o + 1u] << 16u) |
               ((uint32_t)block[o + 2u] << 8u) | (uint32_t)block[o + 3u];
    }
    for (uint32_t i = 16u; i < 64u; ++i) {
        uint32_t s_lo = sp_rotr_word(w[i - 15u], 7u) ^ sp_rotr_word(w[i - 15u], 18u) ^ (w[i - 15u] >> 3u);
        uint32_t s_hi = sp_rotr_word(w[i - 2u], 17u) ^ sp_rotr_word(w[i - 2u], 19u) ^ (w[i - 2u] >> 10u);
        w[i] = w[i - 16u] + s_lo + w[i - 7u] + s_hi;
    }
}

static const uint32_t g_sp_sha_k[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u,
    0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u,
    0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
    0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u,
    0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u,
    0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u,
    0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u,
    0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
    0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
};

static void sp_sha_transform(sp_sha256_t *ctx, const uint8_t block[SP_SKL2_SHA256_BLOCK])
{
    uint32_t w[64];
    uint32_t v[8];

    sp_sha_schedule(block, w);
    memcpy(v, ctx->state, sizeof(v));
    for (uint32_t i = 0u; i < 64u; ++i) {
        uint32_t sig_e = sp_rotr_word(v[4], 6u) ^ sp_rotr_word(v[4], 11u) ^ sp_rotr_word(v[4], 25u);
        uint32_t ch = (v[4] & v[5]) ^ ((~v[4]) & v[6]);
        uint32_t tmp_a = v[7] + sig_e + ch + g_sp_sha_k[i] + w[i];
        uint32_t sig_a = sp_rotr_word(v[0], 2u) ^ sp_rotr_word(v[0], 13u) ^ sp_rotr_word(v[0], 22u);
        uint32_t maj = (v[0] & v[1]) ^ (v[0] & v[2]) ^ (v[1] & v[2]);
        v[7] = v[6];
        v[6] = v[5];
        v[5] = v[4];
        v[4] = v[3] + tmp_a;
        v[3] = v[2];
        v[2] = v[1];
        v[1] = v[0];
        v[0] = tmp_a + sig_a + maj;
    }
    for (uint32_t i = 0u; i < 8u; ++i) {
        ctx->state[i] += v[i];
    }
}

static void sp_sha_compute(const uint8_t *data, size_t len, uint8_t digest[SP_SKL2_SHA256_BYTES])
{
    static const uint32_t iv[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u
    };
    sp_sha256_t ctx;
    size_t pos = 0u;

    memcpy(ctx.state, iv, sizeof(iv));
    ctx.bit_len = (uint64_t)len * 8u;
    while (pos + SP_SKL2_SHA256_BLOCK <= len) {
        sp_sha_transform(&ctx, data + pos);
        pos += SP_SKL2_SHA256_BLOCK;
    }
    ctx.block_len = len - pos;
    if (ctx.block_len > 0u) {
        memcpy(ctx.block, data + pos, ctx.block_len);
    }
    ctx.block[ctx.block_len++] = 0x80u;
    if (ctx.block_len > SP_SKL2_SHA256_BLOCK - sizeof(uint64_t)) {
        memset(ctx.block + ctx.block_len, 0, SP_SKL2_SHA256_BLOCK - ctx.block_len);
        sp_sha_transform(&ctx, ctx.block);
        ctx.block_len = 0u;
    }
    memset(ctx.block + ctx.block_len, 0, SP_SKL2_SHA256_BLOCK - sizeof(uint64_t) - ctx.block_len);
    for (uint32_t i = 0u; i < (uint32_t)sizeof(uint64_t); ++i) {
        ctx.block[SP_SKL2_SHA256_BLOCK - 1u - i] = (uint8_t)(ctx.bit_len >> (i * 8u));
    }
    sp_sha_transform(&ctx, ctx.block);
    for (uint32_t i = 0u; i < 8u; ++i) {
        size_t o = (size_t)i * sizeof(uint32_t);
        digest[o] = (uint8_t)(ctx.state[i] >> 24u);
        digest[o + 1u] = (uint8_t)(ctx.state[i] >> 16u);
        digest[o + 2u] = (uint8_t)(ctx.state[i] >> 8u);
        digest[o + 3u] = (uint8_t)ctx.state[i];
    }
}

static uint32_t sp_unpack_word(const uint8_t *p)
{
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8u) | ((uint32_t)p[2] << 16u) | ((uint32_t)p[3] << 24u);
}

static uint64_t sp_unpack_quad(const uint8_t *p)
{
    uint64_t v = 0u;
    for (uint32_t i = 0u; i < (uint32_t)sizeof(uint64_t); ++i) {
        v |= ((uint64_t)p[i]) << (i * 8u);
    }
    return v;
}

static uint8_t *sp_read_bundle_bytes(const char *path, size_t *len_out)
{
    size_t n = 0u;
    int32_t rrc = read_file_into_buf(path, g_cli_bundle_buf, (size_t)SP_CLI_MAX_BUNDLE, &n);
    if (rrc == -1) {
        return NULL;
    }
    if (rrc == -2) {
        fprintf(stderr, "sparkpipe_cli: invalid bundle size for %s\n", path);
        return NULL;
    }
    if (rrc != 0) {
        fprintf(stderr, "sparkpipe_cli: read failed for %s\n", path);
        return NULL;
    }
    if (n < sizeof(sp_skl2_header_t)) {
        fprintf(stderr, "FAIL %s: truncated header (%zu < %zu)\n", path, n, sizeof(sp_skl2_header_t));
        return NULL;
    }
    *len_out = n;
    return g_cli_bundle_buf;
}

static size_t sp_unpack_skl2_hdr(const uint8_t *raw, sp_skl2_header_t *hdr)
{
    size_t off = 0u;
    size_t sha_off;
    memset(hdr, 0, sizeof(*hdr));
    memcpy(hdr->magic, raw + off, sizeof(hdr->magic));
    off += sizeof(hdr->magic);
    hdr->version = sp_unpack_word(raw + off);
    off += sizeof(uint32_t);
    hdr->header_bytes = sp_unpack_word(raw + off);
    off += sizeof(uint32_t);
    memcpy(hdr->arch, raw + off, sizeof(hdr->arch));
    off += sizeof(hdr->arch);
    memcpy(hdr->primitive_name, raw + off, sizeof(hdr->primitive_name));
    off += sizeof(hdr->primitive_name);
    memcpy(hdr->primitive_version, raw + off, sizeof(hdr->primitive_version));
    off += sizeof(hdr->primitive_version);
    sha_off = off;
    memcpy(hdr->sha256, raw + off, sizeof(hdr->sha256));
    off += sizeof(hdr->sha256);
    hdr->kernel_count = sp_unpack_word(raw + off);
    off += sizeof(uint32_t);
    hdr->kernel_table_bytes = sp_unpack_word(raw + off);
    off += sizeof(uint32_t);
    hdr->manifest_bytes = sp_unpack_quad(raw + off);
    off += sizeof(uint64_t);
    hdr->cubin_bytes = sp_unpack_quad(raw + off);
    return sha_off;
}

static bool sp_hdr_strings_valid(const sp_skl2_header_t *hdr)
{
    bool arch_ok = memchr(hdr->arch, '\0', sizeof(hdr->arch)) != NULL;
    bool name_ok = memchr(hdr->primitive_name, '\0', sizeof(hdr->primitive_name)) != NULL;
    bool ver_ok = memchr(hdr->primitive_version, '\0', sizeof(hdr->primitive_version)) != NULL;
    if (!arch_ok || !name_ok || !ver_ok) {
        return false;
    }
    return hdr->kernel_count > 0u && hdr->kernel_count <= (uint32_t)SP_SKL2_MAX_KERNELS;
}

static int32_t sp_check_kernel_names(const char *path, const char *kt_ptr, size_t kt, uint32_t count)
{
    size_t cursor = 0u;
    for (uint32_t i = 0u; i < count; ++i) {
        const void *nul = cursor < kt ? memchr(kt_ptr + cursor, '\0', kt - cursor) : NULL;
        if (nul == NULL || (const char *)nul == kt_ptr + cursor) {
            fprintf(stderr, "FAIL %s: malformed kernel name table\n", path);
            return 1;
        }
        cursor = (size_t)((const char *)nul - kt_ptr) + 1u;
    }
    if (cursor != kt) {
        fprintf(stderr, "FAIL %s: trailing bytes in kernel name table\n", path);
        return 1;
    }
    return 0;
}

static int32_t sp_validate_skl2_hdr(const char *path, const uint8_t *raw, size_t n, const sp_skl2_header_t *hdr)
{
    static const uint8_t expected_magic[SP_SKL2_MAGIC_LEN] = {'S', 'K', 'L', '2', 'B', 'I', 'N', '\0'};
    uint64_t rem;
    uint64_t kt = (uint64_t)hdr->kernel_table_bytes;
    uint64_t mb = hdr->manifest_bytes;
    uint64_t cb = hdr->cubin_bytes;

    if (memcmp(hdr->magic, expected_magic, sizeof(expected_magic)) != 0 ||
        hdr->version != (uint32_t)SP_SKL2_VERSION ||
        hdr->header_bytes != (uint32_t)sizeof(sp_skl2_header_t)) {
        fprintf(stderr, "FAIL %s: bad header magic/version/bytes\n", path);
        return 1;
    }
    if (!sp_hdr_strings_valid(hdr)) {
        fprintf(stderr, "FAIL %s: invalid header strings or kernel_count\n", path);
        return 1;
    }
    rem = (uint64_t)n - (uint64_t)hdr->header_bytes;
    if (kt > rem || mb > rem - kt || cb != rem - kt - mb) {
        fprintf(stderr, "FAIL %s: payload section bounds mismatch\n", path);
        return 1;
    }
    if (mb < 2u || cb == 0u) {
        fprintf(stderr, "FAIL %s: payload section bounds mismatch\n", path);
        return 1;
    }
    if (memchr(raw + hdr->header_bytes + (size_t)kt, '\0', (size_t)mb) !=
        raw + hdr->header_bytes + (size_t)kt + (size_t)mb - 1u) {
        fprintf(stderr, "FAIL %s: manifest not NUL-terminated\n", path);
        return 1;
    }
    return sp_check_kernel_names(path, (const char *)(raw + hdr->header_bytes), (size_t)kt, hdr->kernel_count);
}

static int32_t cmd_verify_bundle(const char *path)
{
    size_t n = 0u;
    uint8_t *raw = sp_read_bundle_bytes(path, &n);
    sp_skl2_header_t hdr;
    size_t sha_off;
    uint8_t digest[SP_SKL2_SHA256_BYTES];

    if (!raw) {
        return 1;
    }
    sha_off = sp_unpack_skl2_hdr(raw, &hdr);
    if (sp_validate_skl2_hdr(path, raw, n, &hdr) != 0) {
        return 1;
    }
    memset(raw + sha_off, 0, sizeof(hdr.sha256));
    sp_sha_compute(raw, n, digest);
    if (memcmp(digest, hdr.sha256, sizeof(digest)) != 0) {
        fprintf(stderr, "FAIL %s: SHA-256 mismatch\n", path);
        return 1;
    }
    printf("PASS %s: version=%" PRIu32 " arch=%s primitive=%s@%s kernels=%" PRIu32
        " manifest=%" PRIu64 "B cubin=%" PRIu64 "B sha256=",
        path, hdr.version, hdr.arch, hdr.primitive_name, hdr.primitive_version,
        hdr.kernel_count, hdr.manifest_bytes - 1u, hdr.cubin_bytes);
    for (size_t i = 0u; i < sizeof(digest); ++i) {
        printf("%02" PRIx32, (uint32_t)digest[i]);
    }
    fputc('\n', stdout);
    return 0;
}

static void print_usage(FILE *fp)
{
    fprintf(fp,
        "usage:\n"
        "  sparkpipe_cli status <url> [--metrics] [--token <tok> | --token-file <path>] [--timeout <sec>]\n"
        "  sparkpipe_cli swap <hub_url> <model_id> [--force] [--token <tok> | --token-file <path>] [--timeout <sec>]\n"
        "  sparkpipe_cli models <url> [--token <tok> | --token-file <path>] [--timeout <sec>]\n"
        "  sparkpipe_cli reload-kernels <url> [--dir <bundle_dir>] [--token <tok> | --token-file <path>]"
        " [--timeout <sec>]\n"
        "  sparkpipe_cli verify-bundle <file.skl2bin>\n"
        "  sparkpipe_cli pack-path <adapter.json>\n");
}

static int32_t parse_timeout_arg(const char *ts, int32_t *out)
{
    uint64_t acc = 0u;
    size_t i = 0u;
    if (ts[0] == '\0') {
        fprintf(stderr, "sparkpipe_cli: invalid --timeout %s\n", ts);
        return -1;
    }
    while (ts[i] != '\0') {
        if (ts[i] < '0' || ts[i] > '9') {
            fprintf(stderr, "sparkpipe_cli: invalid --timeout %s\n", ts);
            return -1;
        }
        acc = acc * 10u + (uint64_t)(ts[i] - '0');
        if (acc > 86400u) {
            fprintf(stderr, "sparkpipe_cli: invalid --timeout %s\n", ts);
            return -1;
        }
        i++;
    }
    if (acc < 1u) {
        fprintf(stderr, "sparkpipe_cli: invalid --timeout %s\n", ts);
        return -1;
    }
    *out = (int32_t)acc;
    return 0;
}

static int32_t parse_one_flag(int32_t argc, char **argv, int32_t *idx, sp_cli_opts_t *opts)
{
    int32_t i = *idx;
    bool has_val = (i + 1 < argc);

    if (strcmp(argv[i], "--token") == 0 && has_val) {
        snprintf(opts->token, sizeof(opts->token), "%s", argv[++(*idx)]);
        return 0;
    }
    if (strcmp(argv[i], "--token-file") == 0 && has_val) {
        return read_token_file(argv[++(*idx)], opts->token, sizeof(opts->token));
    }
    if (strcmp(argv[i], "--timeout") == 0 && has_val) {
        return parse_timeout_arg(argv[++(*idx)], &opts->timeout_sec);
    }
    if (opts->allow_metrics && strcmp(argv[i], "--metrics") == 0) {
        opts->metrics = true;
        return 0;
    }
    if (opts->allow_force && strcmp(argv[i], "--force") == 0) {
        opts->force = true;
        return 0;
    }
    if (opts->allow_dir && strcmp(argv[i], "--dir") == 0 && has_val) {
        opts->bundle_dir = argv[++(*idx)];
        return 0;
    }
    fprintf(stderr, "sparkpipe_cli: unknown option %s\n", argv[i]);
    return -1;
}

static int32_t parse_common_flags(int32_t argc, char **argv, int32_t start, sp_cli_opts_t *opts)
{
    for (int32_t i = start; i < argc; i++) {
        if (parse_one_flag(argc, argv, &i, opts) != 0) {
            return -1;
        }
    }
    return 0;
}

static int32_t emit_response(const sp_http_resp_t *resp)
{
    if (resp->body_len > 0u) {
        (void)fwrite(resp->body, sizeof(char), resp->body_len, stdout);
        if (resp->body[resp->body_len - 1u] != '\n') {
            fputc('\n', stdout);
        }
    }
    if (resp->status_code < 200 || resp->status_code >= 300) {
        fprintf(stderr, "sparkpipe_cli: HTTP %" PRId32 "\n", resp->status_code);
        return 1;
    }
    return 0;
}

static int32_t run_http_cmd(const char *method, const char *raw_url, const char *def_path,
                            const char *payload, const sp_cli_opts_t *opts)
{
    sp_url_t url;
    sp_http_resp_t resp;
    sp_http_req_t req;

    if (parse_http_url(raw_url, def_path, &url) != 0) {
        fprintf(stderr, "sparkpipe_cli: invalid url %s\n", raw_url);
        return 2;
    }
    req.method = method;
    req.url = &url;
    req.token = opts->token;
    req.req_body = payload;
    req.timeout_sec = opts->timeout_sec;
    if (http_request(&req, &resp) != 0) {
        return 1;
    }
    return emit_response(&resp);
}

static int32_t cmd_reload_kernels(int32_t argc, char **argv, sp_cli_opts_t *opts)
{
    char escaped[SP_CLI_PATH_CAP * 2];
    char payload[SP_CLI_PATH_CAP * 2 + 64];

    if (argc < 3) {
        print_usage(stderr);
        return 2;
    }
    opts->allow_dir = true;
    if (parse_common_flags(argc, argv, 3, opts) != 0) {
        return 2;
    }
    if (opts->bundle_dir && opts->bundle_dir[0] != '\0') {
        if (json_escape(opts->bundle_dir, escaped, sizeof(escaped)) != 0) {
            fprintf(stderr, "sparkpipe_cli: bundle dir too long\n");
            return 2;
        }
        snprintf(payload, sizeof(payload), "{\"dir\":\"%s\"}", escaped);
    } else {
        snprintf(payload, sizeof(payload), "{}");
    }
    return run_http_cmd("POST", argv[2], "/v1/admin/reload_kernels", payload, opts);
}

static int32_t cmd_status_or_models(int32_t argc, char **argv, sp_cli_opts_t *opts, bool is_status)
{
    const char *def_path;
    if (argc < 3) {
        print_usage(stderr);
        return 2;
    }
    opts->allow_metrics = is_status;
    if (parse_common_flags(argc, argv, 3, opts) != 0) {
        return 2;
    }
    if (!is_status) {
        def_path = "/v1/models";
    } else {
        def_path = opts->metrics ? "/metrics" : "/health";
    }
    return run_http_cmd("GET", argv[2], def_path, NULL, opts);
}

static int32_t cmd_swap(int32_t argc, char **argv, sp_cli_opts_t *opts)
{
    char escaped[512];
    char payload[640];

    if (argc < 4) {
        print_usage(stderr);
        return 2;
    }
    opts->allow_force = true;
    if (parse_common_flags(argc, argv, 4, opts) != 0) {
        return 2;
    }
    if (json_escape(argv[3], escaped, sizeof(escaped)) != 0) {
        fprintf(stderr, "sparkpipe_cli: model_id too long\n");
        return 2;
    }
    if (opts->force) {
        snprintf(payload, sizeof(payload), "{\"model\":\"%s\",\"force\":true}", escaped);
    } else {
        snprintf(payload, sizeof(payload), "{\"model\":\"%s\"}", escaped);
    }
    return run_http_cmd("POST", argv[2], "/swap", payload, opts);
}

static int32_t dispatch_local_cmd(const char *cmd, int32_t argc, char **argv)
{
    if (argc != 3) {
        print_usage(stderr);
        return 2;
    }
    return strcmp(cmd, "pack-path") == 0 ? cmd_pack_path(argv[2]) : cmd_verify_bundle(argv[2]);
}

static int32_t dispatch_cli_cmd(const char *cmd, int32_t argc, char **argv, sp_cli_opts_t *opts)
{
    if (strcmp(cmd, "pack-path") == 0 || strcmp(cmd, "verify-bundle") == 0) {
        return dispatch_local_cmd(cmd, argc, argv);
    }
    if (strcmp(cmd, "reload-kernels") == 0) {
        return cmd_reload_kernels(argc, argv, opts);
    }
    if (strcmp(cmd, "status") == 0 || strcmp(cmd, "models") == 0) {
        return cmd_status_or_models(argc, argv, opts, strcmp(cmd, "status") == 0);
    }
    if (strcmp(cmd, "swap") == 0) {
        return cmd_swap(argc, argv, opts);
    }
    fprintf(stderr, "sparkpipe_cli: unknown command %s\n", cmd);
    print_usage(stderr);
    return 2;
}

int main(int argc, char **argv)
{
    sp_cli_opts_t opts;

    signal(SIGPIPE, SIG_IGN);
    memset(&opts, 0, sizeof(opts));
    opts.timeout_sec = SP_CLI_DEFAULT_TIMEOUT;
    if (argc < 2 || strcmp(argv[1], "-h") == 0 || strcmp(argv[1], "--help") == 0) {
        print_usage(argc < 2 ? stderr : stdout);
        return argc < 2 ? 2 : 0;
    }
    return dispatch_cli_cmd(argv[1], (int32_t)argc, argv, &opts);
}
