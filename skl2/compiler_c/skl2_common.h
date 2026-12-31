#ifndef _DEFAULT_SOURCE
#define _DEFAULT_SOURCE
#endif
#ifndef SKL2_COMMON_H
#define SKL2_COMMON_H
#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif
#include <ctype.h>
#include <errno.h>
#include <inttypes.h>
#include <limits.h>
#include <math.h>
#include <setjmp.h>
#include <stdarg.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stddef.h>
typedef const char sk_ch;
typedef const void sk_cvd;
typedef const uint8_t sk_cu8;
typedef const uint32_t sk_cu32;
typedef const uint64_t sk_cu64;
typedef const int32_t sk_ci32;
typedef const size_t sk_csz;
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "sparkpipe/spark_sha256.h"
enum {
    SKL2_ARENA_BLOCK_CAP = 262144u, SKL2_SHA256_BYTES = SPARK_SHA256_DIGEST_BYTES,
    SKL2_SHA256_HEX_LEN = SPARK_SHA256_HEX_BYTES, SKL2_ERR_MSG_CAP = 1024u,
    SKL2_ERR_CODE_CAP = 64u, SKL2_PATH_CAP = 4096u, SKL2_MAX_REGS_PER_VAL = 8u,
    SKL2_REG_LIMIT = 248u, SKL2_UREG_LIMIT = 64u, SKL2_PRED_LIMIT = 8u,
    SKL2_BAR_COUNT = 6u, SKL2_BSSY_MAX_DEPTH = 16u, SKL2_MAX_CCN = 16u,
    SKL2_MAX_NESTING = 4u, SKL2_MAX_KERNEL_STMTS = 80u, SKL2_DUP_WINDOW = 8u
};
typedef struct Skl2ArenaChunk { struct Skl2ArenaChunk *next;
size_t used, cap;
uint8_t data[];
} Skl2ArenaChunk;
typedef struct Skl2Arena { Skl2ArenaChunk *head;
void **ptrs;
size_t pcap, plen, pfill;
struct Skl2Arena *prev;
} Skl2Arena;
typedef struct Skl2Buf { uint8_t *data;
size_t len, cap;
} Skl2Buf;
typedef struct Skl2Vec { void **items;
size_t len, cap;
} Skl2Vec;
typedef struct Skl2MapEntry { sk_ch *key;
uint64_t hash;
void *val;
int32_t used;
} Skl2MapEntry;
typedef struct Skl2Map { Skl2MapEntry *entries;
size_t cap, len;
size_t filled;
sk_ch **order;
size_t order_cap;
} Skl2Map;
typedef const Skl2Map sk_hc0;
typedef struct Skl2Err {
    int32_t has_jmp;
    jmp_buf jmp;
    char code[SKL2_ERR_CODE_CAP];
    char file[SKL2_PATH_CAP];
    int32_t line;
    char msg[SKL2_ERR_MSG_CAP];
} Skl2Err;
typedef enum Skl2TokKind {
    TOK_EOF = 0, TOK_IDENT, TOK_KW, TOK_TYPE, TOK_INT, TOK_HEX, TOK_FLOAT,
    TOK_STRING, TOK_DOTDOT, TOK_FATARROW, TOK_ARROW, TOK_COLON2, TOK_OP2, TOK_OP1
} Skl2TokKind;
typedef struct Skl2Tok { Skl2TokKind kind;
sk_ch *val;
int32_t line;
} Skl2Tok;
typedef enum Skl2ExprKind {
    EXPR_INT = 0, EXPR_FLOAT, EXPR_STR, EXPR_IDENT, EXPR_UN,
    EXPR_BIN, EXPR_TERNARY, EXPR_CALL, EXPR_INDEX, EXPR_FIELD
} Skl2ExprKind;
typedef struct Skl2Expr Skl2Expr;
typedef const Skl2Expr sk_ce0;
struct Skl2Expr {
    Skl2ExprKind kind;
    int64_t ival;
    uint8_t is_u64, explicit_u;
    double fval;
    sk_ch *sval, *op;
    Skl2Expr *a, *b, *c, **args;
    size_t arg_count;
};
typedef enum Skl2StmtKind {
    STMT_SHARED = 0, STMT_REG_ARRAY, STMT_DECL, STMT_RETURN, STMT_BREAK, STMT_WHILE, STMT_ASSIGN,
    STMT_EXPR, STMT_IF, STMT_IF_CONSTEXPR, STMT_UNROLL, STMT_FOR, STMT_PIPELINE_FOR
} Skl2StmtKind;
typedef struct Skl2Stmt Skl2Stmt;
typedef const Skl2Stmt sk_cs0;
typedef struct Skl2StmtList { Skl2Stmt **items;
size_t len, cap;
} Skl2StmtList;
struct Skl2Stmt {
    Skl2StmtKind kind;
    int32_t line;
    sk_ch *storage, *vtype, *name, *op;
    Skl2Expr *e1, *e2, *e3;
    Skl2Stmt *step;
    Skl2StmtList body, else_body;
};
typedef struct Skl2Attr { int32_t has_pdl;
int32_t has_export, has_cluster;
int32_t cluster[3];
sk_ch *concept_name;
} Skl2Attr;
typedef struct Skl2ParamDef { sk_ch *name;
sk_ch *type;
int32_t is_ptr, is_blob;
Skl2Expr *blob_bytes, *blob_align;
Skl2Expr *cond;
} Skl2ParamDef;
typedef struct Skl2KernelDef {
    sk_ch *name, **tparams;
    size_t tparam_count;
    Skl2Expr *block_expr, *regs_expr;
    Skl2ParamDef *params;
    size_t param_count;
    Skl2StmtList body;
    Skl2Attr attrs;
    int32_t is_template, is_private;
    sk_ch *file;
    int32_t line;
} Skl2KernelDef;
typedef struct Skl2MacroDef { sk_ch *name;
sk_ch **params;
size_t param_count;
Skl2StmtList body;
Skl2Attr attrs;
sk_ch *file;
int32_t line;
} Skl2MacroDef;
typedef struct Skl2InstDef { sk_ch *tpl_name;
Skl2Expr **args;
size_t arg_count;
sk_ch *name, *file;
int32_t line;
} Skl2InstDef;
typedef struct Skl2ConstDef { sk_ch *name;
Skl2Expr *expr;
sk_ch *file;
int32_t line;
} Skl2ConstDef;
typedef struct Skl2UseDef { sk_ch *ref;
sk_ch *version, *file;
int32_t line;
} Skl2UseDef;
typedef struct Skl2PolicyRule { Skl2Expr *cond;
sk_ch *target;
} Skl2PolicyRule;
typedef struct Skl2Policy { Skl2PolicyRule *rules;
size_t rule_count;
sk_ch *default_target;
} Skl2Policy;
typedef struct Skl2Fusion { sk_ch **lhs;
size_t lhs_count;
sk_ch *rhs;
} Skl2Fusion;
typedef enum Skl2KvKind {
    KV_NULL = 0, KV_BOOL, KV_INT, KV_FLOAT, KV_STR, KV_LIST, KV_BLOCK, KV_CALL, KV_POLICY, KV_USES, KV_FUSIONS
} Skl2KvKind;
typedef struct Skl2KvVal Skl2KvVal;
typedef struct Skl2KvBlock { Skl2Map fields;
sk_ch *file;
int32_t line;
} Skl2KvBlock;
struct Skl2KvVal {
    Skl2KvKind kind;
    int32_t bval;
    int64_t ival;
    uint8_t is_u64;
    double fval;
    sk_ch *sval;
    Skl2KvVal **items;
    size_t count;
    Skl2KvBlock *block;
    Skl2Policy *policy;
    Skl2UseDef *uses;
    size_t use_count;
    Skl2Fusion *fusions;
    size_t fusion_count;
};
typedef struct Skl2PrimDef { sk_ch *name;
sk_ch *version;
Skl2KvBlock *spec;
sk_ch *file;
int32_t line;
} Skl2PrimDef;
typedef struct Skl2ModelDef { sk_ch *name;
sk_ch *version, *extends;
sk_ch *extends_version;
Skl2KvBlock *spec;
sk_ch *file;
int32_t line;
} Skl2ModelDef;
typedef struct Skl2Import { sk_ch *path;
int32_t line;
} Skl2Import;
typedef struct Skl2Unit {
    Skl2Vec files, imports, uses;
    Skl2Map consts, codecs;
    Skl2Map epilogues, concepts;
    Skl2Map primitives, macros;
    Skl2Map templates;
    Skl2Vec instantiations, kernels;
    Skl2Map models;
} Skl2Unit;
typedef const Skl2Unit sk_hc1;
typedef enum Skl2MetaKind { META_NONE = 0, META_INT, META_FLOAT, META_STR, META_DICT } Skl2MetaKind;
typedef struct Skl2MetaVal { Skl2MetaKind kind;
int64_t ival;
uint8_t is_u64, explicit_u;
double fval;
sk_ch *sval;
Skl2Map *dict;
} Skl2MetaVal;
typedef struct Skl2LoweredParam { sk_ch *name;
sk_ch *type;
int32_t is_ptr, is_blob;
uint32_t blob_bytes, blob_align;
} Skl2LoweredParam;
typedef struct Skl2LoweredKernel {
    sk_ch *name, *file;
    int32_t line, pdl;
    uint32_t block, regs;
    Skl2LoweredParam *params;
    size_t param_count;
    Skl2StmtList body;
    int32_t has_cluster;
    uint32_t cluster[3];
    Skl2Map reg_arrays;
} Skl2LoweredKernel;
typedef struct Skl2LoweredProg { Skl2Map consts;
Skl2LoweredKernel **kernels;
size_t kernel_count;
} Skl2LoweredProg;
typedef struct Skl2ParamMeta { sk_ch *name;
sk_ch *kind;
uint32_t align, bytes;
uint32_t offset;
} Skl2ParamMeta;
typedef struct Skl2Insn { uint64_t lo;
uint64_t hi;
} Skl2Insn;
typedef struct Skl2KernelImage {
    sk_ch *name;
    Skl2Insn *insns;
    size_t insn_count;
    Skl2ParamMeta *params;
    size_t param_count;
    uint32_t param_bytes, registers, uregisters, max_threads, barriers, smem_bytes, stack_bytes;
    int32_t has_cluster;
    uint32_t cluster[3];
} Skl2KernelImage;
typedef struct Skl2ResolvedModel {
    sk_ch *name, *version;
    Skl2Vec inheritance;
    uint32_t resolved_fields, diff_fields;
    Skl2Map resolved_primitives;
    Skl2KvBlock *spec;
    Skl2Vec fusions, kernels;
    Skl2Vec compiled_kernels;
} Skl2ResolvedModel;
typedef struct Skl2ModelPlan { Skl2Map models;
Skl2Vec unique_kernels;
Skl2Map shared_kernels;
double dedup_ratio;
} Skl2ModelPlan;
typedef struct Skl2Rename { sk_ch *src;
sk_ch *dst;
} Skl2Rename;
void skl2_arena_init(Skl2Arena *);
void skl2_arena_free(Skl2Arena *);
void *skl2_arena_alloc(Skl2Arena *, size_t);
char *skl2_arena_strdup(Skl2Arena *, sk_ch *);
char *skl2_arena_strndup(Skl2Arena *, sk_ch *, size_t);
char *skl2_arena_sprintf(Skl2Arena *, sk_ch *, ...);
void skl2_buf_init(Skl2Buf *);
void skl2_buf_free(Skl2Buf *);
void skl2_buf_reserve(Skl2Buf *, size_t);
void skl2_buf_push(Skl2Buf *, sk_cvd *, size_t);
void skl2_buf_put_le(Skl2Buf *, uint64_t, size_t);
#define skl2_buf_push_u8(b, v) skl2_buf_put_le((b), (uint8_t)(v), 1u)
#define skl2_buf_push_u16(b, v) skl2_buf_put_le((b), (uint16_t)(v), 2u)
#define skl2_buf_push_u32(b, v) skl2_buf_put_le((b), (uint32_t)(v), 4u)
#define skl2_buf_push_u64(b, v) skl2_buf_put_le((b), (uint64_t)(v), 8u)
void skl2_buf_push_zeros(Skl2Buf *, size_t);
void skl2_buf_puts(Skl2Buf *, sk_ch *);
void skl2_buf_printf(Skl2Buf *, sk_ch *, ...);
void skl2_vec_init(Skl2Vec *);
void skl2_vec_free(Skl2Vec *);
void skl2_vec_push(Skl2Vec *, void *);
void skl2_map_init(Skl2Map *);
void skl2_map_free(Skl2Map *);
void *skl2_map_get(sk_hc0 *, sk_ch *);
int32_t skl2_map_has(sk_hc0 *, sk_ch *);
void skl2_map_set(Skl2Map *, sk_ch *, void *);
void skl2_map_del(Skl2Map *, sk_ch *);
void *skl2_xmalloc(size_t);
void *skl2_xcalloc(size_t, size_t);
void *skl2_xrealloc(void *, size_t);
void skl2_xfree(void *);
char *skl2_read_file(sk_ch *, size_t *);
void skl2_stmt_list_push(Skl2StmtList *, Skl2Stmt *);
int32_t skl2_str_in_list(sk_ch *, sk_ch *const *list, size_t);
int32_t skl2_str_cmp_ptr(sk_cvd *, sk_cvd *);
int32_t skl2_is_c_ident(sk_ch *);
void skl2_split_ver_spec(Skl2Arena *, sk_ch *, sk_ch **, sk_ch **);
void skl2_walk_expr(sk_ce0 *e, void (*fn)(sk_ce0 *, void *), void *ctx);
void skl2_walk_stmt_exprs(sk_cs0 *st, int32_t skip_plain_lhs, void (*fn)(sk_ce0 *, void *), void *ctx);
int32_t skl2_walk_stmts(const Skl2StmtList *stmts, int32_t (*fn)(sk_cs0 *, void *), void *ctx);
int32_t sklc_arch_info(sk_ch *, uint32_t *, sk_ch **, uint32_t *);
static inline void skl2_sha256_hex(sk_cvd *data, size_t len, char out[SKL2_SHA256_HEX_LEN]) {
    (void)SparkSha256Bytes(data, len, out);
}
static inline int32_t skl2_stmt_has_body(Skl2StmtKind k) {
    return k == STMT_IF || k == STMT_IF_CONSTEXPR || k == STMT_WHILE ||
           k == STMT_UNROLL || k == STMT_FOR || k == STMT_PIPELINE_FOR;
}
static inline int32_t skl2_meta_truthy(const Skl2MetaVal *v) {
    if (v->kind == META_INT) return v->ival != 0;
    if (v->kind == META_FLOAT) return v->fval != 0.0;
    if (v->kind == META_STR) return v->sval && v->sval[0] != '\0';
    return v->kind == META_DICT;
}
typedef struct {
    sk_ch *code, *file;
    int32_t line;
} Skl2FailLoc;
void skl2_fail_loc(Skl2Err *, Skl2FailLoc, sk_ch *, ...);
#define skl2_fail(e, c, f, l, ...) \
    skl2_fail_loc((e), (Skl2FailLoc){ (c), (f), (l) }, __VA_ARGS__)
enum {
    SKL2_MAX_AST_DEPTH = 128u,
    SKL2_MAX_WALK_DEPTH = 256u
};
typedef struct {
    sk_ch *data;
    size_t len;
} Skl2SrcSlice;
typedef struct {
    sk_ch *pfx;
    int64_t len;
} Skl2RegArr;
Skl2Tok *skl2_tokenize_slice(Skl2Arena *, Skl2Err *, Skl2SrcSlice, sk_ch *, size_t *);
Skl2Tok *skl2_tokenize(Skl2Arena *, Skl2Err *, sk_ch *, sk_ch *, size_t *);
Skl2Unit *skl2_parse_slice(Skl2Arena *, Skl2Err *, Skl2SrcSlice, sk_ch *);
Skl2Unit *skl2_parse_file(Skl2Arena *, Skl2Err *, sk_ch *, sk_ch *);
typedef struct {
    sk_ch **paths;
    size_t path_count;
    sk_ch **roots;
    size_t root_count;
} Skl2LoadReq;
Skl2Unit *skl2_load_unit_req(Skl2Arena *, Skl2Err *, const Skl2LoadReq *);
#define skl2_load_unit(a, e, p, pn, r, rn) \
    skl2_load_unit_req((a), (e), &(Skl2LoadReq){ (p), (pn), (r), (rn) })
typedef struct {
    char *buf;
    size_t cap;
} Skl2ErrBuf;
int32_t skl2_eval_meta_buf(Skl2Arena *, sk_ce0 *, sk_hc0 *, Skl2MetaVal *, Skl2ErrBuf);
#define skl2_eval_meta(a, e, env, out, b, c) \
    skl2_eval_meta_buf((a), (e), (env), (out), (Skl2ErrBuf){ (b), (c) })
int32_t skl2_try_eval_meta(Skl2Arena *, sk_ce0 *, sk_hc0 *, Skl2MetaVal *);
int32_t skl2_expr_equal(sk_ce0 *, sk_ce0 *);
int32_t skl2_fnmatch(sk_ch *, sk_ch *);
void skl2_cid(sk_ch *, char *, size_t);
void skl2_cid_upper(sk_ch *, char *, size_t);
void skl2_check_anti_slop(Skl2Arena *, Skl2Err *, sk_hc1 *, int32_t);
void skl2_audit_repo(Skl2Arena *, Skl2Err *, sk_ch *, Skl2Buf *);
typedef struct {
    sk_hc1 *unit;
    sk_hc0 *only_set, *renames;
    int32_t allow_unused_lib;
} Skl2LowerReq;
Skl2LoweredProg *skl2_lower_unit_req(Skl2Arena *, Skl2Err *, const Skl2LowerReq *);
#define skl2_lower_unit(a, e, u, os, rn, al) \
    skl2_lower_unit_req((a), (e), &(Skl2LowerReq){ (u), (os), (rn), (al) })
Skl2ModelPlan *skl2_resolve_models(Skl2Arena *, Skl2Err *, sk_hc1 *, sk_ch **, size_t);
typedef struct {
    sk_hc0 *table;
    sk_ch *name, *version, *kind;
} Skl2VerReq;
sk_ch *skl2_resolve_ver_req(Skl2Err *, const Skl2VerReq *, void **);
#define skl2_resolve_version(e, t, n, v, k, o) \
    skl2_resolve_ver_req((e), &(Skl2VerReq){ (t), (n), (v), (k) }, (o))
typedef struct {
    sk_hc1 *unit;
    sk_ch **prim_specs;
    size_t spec_count;
    sk_hc0 *avail;
    Skl2Map *out_picked;
} Skl2PrimSelReq;
void skl2_select_prim_req(Skl2Arena *, Skl2Err *, const Skl2PrimSelReq *);
#define skl2_select_primitive_kernels(a, e, u, ps, sc, av, op) \
    skl2_select_prim_req((a), (e), &(Skl2PrimSelReq){ (u), (ps), (sc), (av), (op) })
void skl2_match_bundle_patterns(sk_hc0 *, Skl2KvVal *const *patterns, size_t, Skl2Map *);
typedef struct {
    sk_hc1 *unit;
    sk_ch **model_names;
    size_t model_count;
} Skl2LockReq;
void skl2_build_lock_req(Skl2Arena *, Skl2Err *, const Skl2LockReq *, Skl2Buf *);
#define skl2_build_lockfile_json(a, e, u, mn, mc, oj) \
    skl2_build_lock_req((a), (e), &(Skl2LockReq){ (u), (mn), (mc) }, (oj))
void skl2_verify_lockfile(Skl2Arena *, Skl2Err *, sk_hc1 *, sk_ch *);
void skl2_emit_plan_json(Skl2Arena *, const Skl2ModelPlan *, Skl2Buf *);
#define skl2_emit_model_plan_json skl2_emit_plan_json
typedef struct {
    sk_hc1 *unit;
    sk_ch *prim_name, *version;
    const Skl2ModelPlan *plan;
    sk_ch *fallback_include;
} Skl2PolHdrReq;
void skl2_emit_pol_hdr(Skl2Arena *, Skl2Err *, const Skl2PolHdrReq *, Skl2Buf *);
#define skl2_emit_policy_header(a, e, u, pn, v, pl, fb, o) \
    skl2_emit_pol_hdr((a), (e), &(Skl2PolHdrReq){ (u), (pn), (v), (pl), (fb) }, (o))
typedef struct {
    Skl2KernelImage *const *images;
    size_t count;
    const Skl2ModelPlan *plan;
    sk_ch *arch;
    sk_hc1 *unit;
} Skl2CHdrReq;
void skl2_emit_c_hdr(Skl2Arena *, Skl2Err *, const Skl2CHdrReq *, Skl2Buf *);
#define skl2_emit_c_header(a, e, im, n, pl, ar, u, o) \
    skl2_emit_c_hdr((a), (e), &(Skl2CHdrReq){ (im), (n), (pl), (ar), (u) }, (o))
typedef struct {
    Skl2KernelImage *const *images;
    size_t count;
    sk_cu8 *cubin;
    size_t cubin_len;
    sk_ch *manifest;
    size_t manifest_len;
    sk_ch *prefix, *arch;
} Skl2EmbedHdrReq;
void skl2_emit_embed_hdr(Skl2Arena *, Skl2Err *, const Skl2EmbedHdrReq *, Skl2Buf *);
#define skl2_emit_embedded_c_header(a, e, im, n, cb, cl, mf, ml, pf, ar, o) \
    skl2_emit_embed_hdr((a), (e), &(Skl2EmbedHdrReq){ (im), (n), (cb), (cl), (mf), (ml), (pf), (ar) }, (o))
void skl2_dump_ir_json(const Skl2LoweredProg *, Skl2Buf *);
Skl2KernelImage **sklc_compile_program(Skl2Arena *, Skl2Err *, const Skl2LoweredProg *, int32_t, size_t *);
Skl2KernelImage **sklc_compile_metal_program(Skl2Arena *, Skl2Err *, const Skl2LoweredProg *, Skl2Buf *, size_t *);
void sklc_build_cubin(Skl2Err *, Skl2KernelImage *const *images, size_t, sk_ch *, Skl2Buf *);
typedef struct {
    Skl2KernelImage *const *images;
    size_t count;
    sk_cu8 *cubin;
    size_t cubin_len;
    sk_ch *source_label;
    sk_cu8 *source_bytes;
    size_t source_len;
    sk_ch *arch;
} SklcManifestReq;
void sklc_build_manifest_req(const SklcManifestReq *, Skl2Buf *);
#define sklc_build_manifest(im, n, cb, cl, sl, sb, sbl, ar, om) \
    sklc_build_manifest_req(&(SklcManifestReq){ (im), (n), (cb), (cl), (sl), (sb), (sbl), (ar) }, (om))
void sklc_nvrm_short_name(sk_ch *, char out[65]);
typedef struct {
    Skl2KernelImage *const *images;
    size_t count;
    sk_cu8 *cubin;
    size_t cubin_len;
    sk_ch *manifest;
    size_t manifest_len;
    sk_ch *arch, *prim_name, *prim_version;
} SklcBundleReq;
void sklc_emit_bundle_req(Skl2Err *, const SklcBundleReq *, Skl2Buf *);
#define sklc_emit_bundle(er, im, n, cb, cl, mf, ml, ar, pn, pv, ob) \
    sklc_emit_bundle_req((er), &(SklcBundleReq){ (im), (n), (cb), (cl), (mf), (ml), (ar), (pn), (pv) }, (ob))
static inline int32_t skl2_streq(sk_ch *a, sk_ch *b) {
    return !strcmp(a, b);
}
static inline int32_t skl2_pipe_has(sk_ch *tbl, sk_ch *s) {
    size_t n = strlen(s);
    for (sk_ch *p = strstr(tbl, s); p; p = strstr(p + 1, s)) {
        if (p > tbl && p[-1] == '|' && p[n] == '|')
            return 1;
    }
    return 0;
}
#ifndef ARRAY_LEN
#define ARRAY_LEN(a) (sizeof(a) / sizeof(*(a)))
#endif
#ifndef ARENA_NEW
#define ARENA_NEW(a, T) ((T *)skl2_arena_alloc((a), sizeof(T)))
#endif
#define SKL2_CFAIL(c, cd, ln, ...) skl2_fail((c)->err, (cd), (c)->file, (ln), __VA_ARGS__)
#define SKL2_ASPF(c, ...) skl2_arena_sprintf((c)->a, __VA_ARGS__)
#define SKL2_PE1(p, v) skl2_p_eat((p), TOK_OP1, (v))
#define SKL2_PEK(p, v) skl2_p_eat((p), TOK_KW, (v))
#define SKL2_PM1(p, v) skl2_p_match((p), TOK_OP1, (v))
#define SKL2_PMK(p, v) skl2_p_match((p), TOK_KW, (v))
#define SKL2_PIK(p, v) skl2_p_is((p), TOK_KW, (v))
typedef const Skl2ArenaChunk sk_ct0;
typedef const Skl2Arena sk_ct1;
typedef const Skl2Buf sk_ct2;
typedef const Skl2Vec sk_ct3;
typedef const Skl2MapEntry sk_ct4;
typedef const Skl2Map sk_ct5;
typedef const Skl2Err sk_ct6;
typedef const Skl2TokKind sk_ct7;
typedef const Skl2Tok sk_ct8;
typedef const Skl2ExprKind sk_ct9;
typedef const Skl2StmtKind sk_ct10;
typedef const Skl2StmtList sk_ct11;
typedef const Skl2Attr sk_ct12;
typedef const Skl2ParamDef sk_ct13;
typedef const Skl2KernelDef sk_ct14;
typedef const Skl2MacroDef sk_ct15;
typedef const Skl2InstDef sk_ct16;
typedef const Skl2ConstDef sk_ct17;
typedef const Skl2UseDef sk_ct18;
typedef const Skl2PolicyRule sk_ct19;
typedef const Skl2Policy sk_ct20;
typedef const Skl2Fusion sk_ct21;
typedef const Skl2KvKind sk_ct22;
typedef const Skl2KvBlock sk_ct23;
typedef const Skl2PrimDef sk_ct24;
typedef const Skl2ModelDef sk_ct25;
typedef const Skl2Import sk_ct26;
typedef const Skl2Unit sk_ct27;
typedef const Skl2MetaKind sk_ct28;
typedef const Skl2MetaVal sk_ct29;
typedef const Skl2LoweredParam sk_ct30;
typedef const Skl2LoweredKernel sk_ct31;
typedef const Skl2LoweredProg sk_ct32;
typedef const Skl2ParamMeta sk_ct33;
typedef const Skl2Insn sk_ct34;
typedef const Skl2KernelImage sk_ct35;
typedef const Skl2ResolvedModel sk_ct36;
typedef const Skl2ModelPlan sk_ct37;
typedef const Skl2Rename sk_ct38;
typedef const Skl2FailLoc sk_ct39;
typedef const Skl2SrcSlice sk_ct40;
typedef const Skl2RegArr sk_ct41;
typedef const Skl2LoadReq sk_ct42;
typedef const Skl2ErrBuf sk_ct43;
typedef const Skl2LowerReq sk_ct44;
typedef const Skl2VerReq sk_ct45;
typedef const Skl2PrimSelReq sk_ct46;
typedef const Skl2LockReq sk_ct47;
typedef const Skl2PolHdrReq sk_ct48;
typedef const Skl2CHdrReq sk_ct49;
typedef const Skl2EmbedHdrReq sk_ct50;
typedef const SklcManifestReq sk_ct51;
typedef const SklcBundleReq sk_ct52;
#endif
