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
size_t used;
size_t cap;
uint8_t data[];
} Skl2ArenaChunk;
typedef struct Skl2Arena { Skl2ArenaChunk *head;
void **ptrs;
size_t pcap, plen, pfill;
struct Skl2Arena *prev;
} Skl2Arena;
typedef struct Skl2Buf { uint8_t *data;
size_t len;
size_t cap;
} Skl2Buf;
typedef struct Skl2Vec { void **items;
size_t len;
size_t cap;
} Skl2Vec;
typedef struct Skl2MapEntry { const char *key;
uint64_t hash;
void *val;
int32_t used;
} Skl2MapEntry;
typedef struct Skl2Map { Skl2MapEntry *entries;
size_t cap;
size_t len;
size_t filled;
const char **order;
size_t order_cap;
} Skl2Map;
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
const char *val;
int32_t line;
} Skl2Tok;
typedef enum Skl2ExprKind {
    EXPR_INT = 0, EXPR_FLOAT, EXPR_STR, EXPR_IDENT, EXPR_UN,
    EXPR_BIN, EXPR_TERNARY, EXPR_CALL, EXPR_INDEX, EXPR_FIELD
} Skl2ExprKind;
typedef struct Skl2Expr Skl2Expr;
struct Skl2Expr {
    Skl2ExprKind kind;
    int64_t ival;
    uint8_t is_u64;
    uint8_t explicit_u;
    double fval;
    const char *sval;
    const char *op;
    Skl2Expr *a;
    Skl2Expr *b;
    Skl2Expr *c;
    Skl2Expr **args;
    size_t arg_count;
};
typedef enum Skl2StmtKind {
    STMT_SHARED = 0, STMT_REG_ARRAY, STMT_DECL, STMT_RETURN, STMT_BREAK, STMT_WHILE, STMT_ASSIGN,
    STMT_EXPR, STMT_IF, STMT_IF_CONSTEXPR, STMT_UNROLL, STMT_FOR, STMT_PIPELINE_FOR
} Skl2StmtKind;
typedef struct Skl2Stmt Skl2Stmt;
typedef struct Skl2StmtList { Skl2Stmt **items;
size_t len;
size_t cap;
} Skl2StmtList;
struct Skl2Stmt {
    Skl2StmtKind kind;
    int32_t line;
    const char *storage;
    const char *vtype;
    const char *name;
    const char *op;
    Skl2Expr *e1;
    Skl2Expr *e2;
    Skl2Expr *e3;
    Skl2Stmt *step;
    Skl2StmtList body;
    Skl2StmtList else_body;
};
typedef struct Skl2Attr { int32_t has_pdl;
int32_t has_export;
int32_t has_cluster;
int32_t cluster[3];
const char *concept_name;
} Skl2Attr;
typedef struct Skl2ParamDef { const char *name;
const char *type;
int32_t is_ptr;
int32_t is_blob;
Skl2Expr *blob_bytes;
Skl2Expr *blob_align;
Skl2Expr *cond;
} Skl2ParamDef;
typedef struct Skl2KernelDef {
    const char *name;
    const char **tparams;
    size_t tparam_count;
    Skl2Expr *block_expr;
    Skl2Expr *regs_expr;
    Skl2ParamDef *params;
    size_t param_count;
    Skl2StmtList body;
    Skl2Attr attrs;
    int32_t is_template;
    int32_t is_private;
    const char *file;
    int32_t line;
} Skl2KernelDef;
typedef struct Skl2MacroDef { const char *name;
const char **params;
size_t param_count;
Skl2StmtList body;
Skl2Attr attrs;
const char *file;
int32_t line;
} Skl2MacroDef;
typedef struct Skl2InstDef { const char *tpl_name;
Skl2Expr **args;
size_t arg_count;
const char *name;
const char *file;
int32_t line;
} Skl2InstDef;
typedef struct Skl2ConstDef { const char *name;
Skl2Expr *expr;
const char *file;
int32_t line;
} Skl2ConstDef;
typedef struct Skl2UseDef { const char *ref;
const char *version;
const char *file;
int32_t line;
} Skl2UseDef;
typedef struct Skl2PolicyRule { Skl2Expr *cond;
const char *target;
} Skl2PolicyRule;
typedef struct Skl2Policy { Skl2PolicyRule *rules;
size_t rule_count;
const char *default_target;
} Skl2Policy;
typedef struct Skl2Fusion { const char **lhs;
size_t lhs_count;
const char *rhs;
} Skl2Fusion;
typedef enum Skl2KvKind {
    KV_NULL = 0, KV_BOOL, KV_INT, KV_FLOAT, KV_STR, KV_LIST, KV_BLOCK, KV_CALL, KV_POLICY, KV_USES, KV_FUSIONS
} Skl2KvKind;
typedef struct Skl2KvVal Skl2KvVal;
typedef struct Skl2KvBlock { Skl2Map fields;
const char *file;
int32_t line;
} Skl2KvBlock;
struct Skl2KvVal {
    Skl2KvKind kind;
    int32_t bval;
    int64_t ival;
    uint8_t is_u64;
    double fval;
    const char *sval;
    Skl2KvVal **items;
    size_t count;
    Skl2KvBlock *block;
    Skl2Policy *policy;
    Skl2UseDef *uses;
    size_t use_count;
    Skl2Fusion *fusions;
    size_t fusion_count;
};
typedef struct Skl2PrimDef { const char *name;
const char *version;
Skl2KvBlock *spec;
const char *file;
int32_t line;
} Skl2PrimDef;
typedef struct Skl2ModelDef { const char *name;
const char *version;
const char *extends;
const char *extends_version;
Skl2KvBlock *spec;
const char *file;
int32_t line;
} Skl2ModelDef;
typedef struct Skl2Import { const char *path;
int32_t line;
} Skl2Import;
typedef struct Skl2Unit {
    Skl2Vec files;
    Skl2Vec imports;
    Skl2Vec uses;
    Skl2Map consts;
    Skl2Map codecs;
    Skl2Map epilogues;
    Skl2Map concepts;
    Skl2Map primitives;
    Skl2Map macros;
    Skl2Map templates;
    Skl2Vec instantiations;
    Skl2Vec kernels;
    Skl2Map models;
} Skl2Unit;
typedef enum Skl2MetaKind { META_NONE = 0, META_INT, META_FLOAT, META_STR, META_DICT } Skl2MetaKind;
typedef struct Skl2MetaVal { Skl2MetaKind kind;
int64_t ival;
uint8_t is_u64;
uint8_t explicit_u;
double fval;
const char *sval;
Skl2Map *dict;
} Skl2MetaVal;
typedef struct Skl2LoweredParam { const char *name;
const char *type;
int32_t is_ptr;
int32_t is_blob;
uint32_t blob_bytes;
uint32_t blob_align;
} Skl2LoweredParam;
typedef struct Skl2LoweredKernel {
    const char *name;
    const char *file;
    int32_t line;
    int32_t pdl;
    uint32_t block;
    uint32_t regs;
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
typedef struct Skl2ParamMeta { const char *name;
const char *kind;
uint32_t align;
uint32_t bytes;
uint32_t offset;
} Skl2ParamMeta;
typedef struct Skl2Insn { uint64_t lo;
uint64_t hi;
} Skl2Insn;
typedef struct Skl2KernelImage {
    const char *name;
    Skl2Insn *insns;
    size_t insn_count;
    Skl2ParamMeta *params;
    size_t param_count;
    uint32_t param_bytes;
    uint32_t registers;
    uint32_t uregisters;
    uint32_t max_threads;
    uint32_t barriers;
    uint32_t smem_bytes;
    uint32_t stack_bytes;
    int32_t has_cluster;
    uint32_t cluster[3];
} Skl2KernelImage;
typedef struct Skl2ResolvedModel {
    const char *name;
    const char *version;
    Skl2Vec inheritance;
    uint32_t resolved_fields;
    uint32_t diff_fields;
    Skl2Map resolved_primitives;
    Skl2KvBlock *spec;
    Skl2Vec fusions;
    Skl2Vec kernels;
    Skl2Vec compiled_kernels;
} Skl2ResolvedModel;
typedef struct Skl2ModelPlan { Skl2Map models;
Skl2Vec unique_kernels;
Skl2Map shared_kernels;
double dedup_ratio;
} Skl2ModelPlan;
typedef struct Skl2Rename { const char *src;
const char *dst;
} Skl2Rename;
void skl2_arena_init(Skl2Arena *a);
void skl2_arena_free(Skl2Arena *a);
void *skl2_arena_alloc(Skl2Arena *a, size_t sz);
char *skl2_arena_strdup(Skl2Arena *a, const char *s);
char *skl2_arena_strndup(Skl2Arena *a, const char *s, size_t n);
char *skl2_arena_sprintf(Skl2Arena *a, const char *fmt, ...);
void skl2_buf_init(Skl2Buf *b);
void skl2_buf_free(Skl2Buf *b);
void skl2_buf_reserve(Skl2Buf *b, size_t extra);
void skl2_buf_push(Skl2Buf *b, const void *data, size_t n);
void skl2_buf_put_le(Skl2Buf *b, uint64_t v, size_t n);
#define skl2_buf_push_u8(b, v) skl2_buf_put_le((b), (uint8_t)(v), 1u)
#define skl2_buf_push_u16(b, v) skl2_buf_put_le((b), (uint16_t)(v), 2u)
#define skl2_buf_push_u32(b, v) skl2_buf_put_le((b), (uint32_t)(v), 4u)
#define skl2_buf_push_u64(b, v) skl2_buf_put_le((b), (uint64_t)(v), 8u)
void skl2_buf_push_zeros(Skl2Buf *b, size_t n);
void skl2_buf_puts(Skl2Buf *b, const char *s);
void skl2_buf_printf(Skl2Buf *b, const char *fmt, ...);
void skl2_vec_init(Skl2Vec *v);
void skl2_vec_free(Skl2Vec *v);
void skl2_vec_push(Skl2Vec *v, void *item);
void skl2_map_init(Skl2Map *m);
void skl2_map_free(Skl2Map *m);
void *skl2_map_get(const Skl2Map *m, const char *key);
int32_t skl2_map_has(const Skl2Map *m, const char *key);
void skl2_map_set(Skl2Map *m, const char *key, void *val);
void skl2_map_del(Skl2Map *m, const char *key);
void *skl2_xmalloc(size_t sz);
void *skl2_xcalloc(size_t cnt, size_t sz);
void *skl2_xrealloc(void *p, size_t sz);
void skl2_xfree(void *p);
char *skl2_read_file(const char *path, size_t *out_len);
void skl2_stmt_list_push(Skl2StmtList *list, Skl2Stmt *st);
int32_t skl2_str_in_list(const char *s, const char *const *list, size_t n);
int32_t skl2_str_cmp_ptr(const void *a, const void *b);
int32_t skl2_is_c_ident(const char *s);
void skl2_split_ver_spec(Skl2Arena *a, const char *spec, const char **out_name, const char **out_ver);
void skl2_walk_expr(const Skl2Expr *e, void (*fn)(const Skl2Expr *, void *), void *ctx);
void skl2_walk_stmt_exprs(const Skl2Stmt *st, int32_t skip_plain_lhs, void (*fn)(const Skl2Expr *, void *), void *ctx);
int32_t skl2_walk_stmts(const Skl2StmtList *stmts, int32_t (*fn)(const Skl2Stmt *, void *), void *ctx);
int32_t sklc_arch_info(const char *arch, uint32_t *out_flags, const char **out_canon, uint32_t *out_sm);
static inline void skl2_sha256_hex(const void *data, size_t len, char out[SKL2_SHA256_HEX_LEN]) {
    (void)SparkSha256Bytes(data, len, out);
}
static inline int32_t skl2_stmt_has_body(Skl2StmtKind k) {
    return k == STMT_IF || k == STMT_IF_CONSTEXPR || k == STMT_WHILE ||
           k == STMT_UNROLL || k == STMT_FOR || k == STMT_PIPELINE_FOR;
}
static inline int32_t skl2_meta_truthy(const Skl2MetaVal *v) {
    if (v->kind == META_INT) return v->ival != 0;
    if (v->kind == META_FLOAT) return v->fval != 0.0;
    if (v->kind == META_STR) return v->sval != NULL && v->sval[0] != '\0';
    return v->kind == META_DICT;
}
typedef struct {
    const char *code;
    const char *file;
    int32_t line;
} Skl2FailLoc;
void skl2_fail_loc(Skl2Err *err, Skl2FailLoc loc, const char *fmt, ...);
#define skl2_fail(e, c, f, l, ...) \
    skl2_fail_loc((e), (Skl2FailLoc){ (c), (f), (l) }, __VA_ARGS__)
enum {
    SKL2_MAX_AST_DEPTH = 128u,
    SKL2_MAX_WALK_DEPTH = 256u
};
typedef struct {
    const char *data;
    size_t len;
} Skl2SrcSlice;
typedef struct {
    const char *pfx;
    int64_t len;
} Skl2RegArr;
Skl2Tok *skl2_tokenize_slice(Skl2Arena *a, Skl2Err *err, Skl2SrcSlice src, const char *file, size_t *out_count);
Skl2Tok *skl2_tokenize(Skl2Arena *a, Skl2Err *err, const char *src, const char *file, size_t *out_count);
Skl2Unit *skl2_parse_slice(Skl2Arena *a, Skl2Err *err, Skl2SrcSlice src, const char *file);
Skl2Unit *skl2_parse_file(Skl2Arena *a, Skl2Err *err, const char *src, const char *file);
typedef struct {
    const char **paths;
    size_t path_count;
    const char **roots;
    size_t root_count;
} Skl2LoadReq;
Skl2Unit *skl2_load_unit_req(Skl2Arena *a, Skl2Err *err, const Skl2LoadReq *req);
#define skl2_load_unit(a, e, p, pn, r, rn) \
    skl2_load_unit_req((a), (e), &(Skl2LoadReq){ (p), (pn), (r), (rn) })
typedef struct {
    char *buf;
    size_t cap;
} Skl2ErrBuf;
int32_t skl2_eval_meta_buf(Skl2Arena *a, const Skl2Expr *e, const Skl2Map *env,
    Skl2MetaVal *out, Skl2ErrBuf eb);
#define skl2_eval_meta(a, e, env, out, b, c) \
    skl2_eval_meta_buf((a), (e), (env), (out), (Skl2ErrBuf){ (b), (c) })
int32_t skl2_try_eval_meta(Skl2Arena *a, const Skl2Expr *e, const Skl2Map *env, Skl2MetaVal *out);
int32_t skl2_expr_equal(const Skl2Expr *a, const Skl2Expr *b);
int32_t skl2_fnmatch(const char *pat, const char *str);
void skl2_cid(const char *s, char *out, size_t cap);
void skl2_cid_upper(const char *s, char *out, size_t cap);
void skl2_check_anti_slop(Skl2Arena *a, Skl2Err *err, const Skl2Unit *unit, int32_t allow_unused_lib);
void skl2_audit_repo(Skl2Arena *a, Skl2Err *err, const char *root_dir, Skl2Buf *out_json);
typedef struct {
    const Skl2Unit *unit;
    const Skl2Map *only_set;
    const Skl2Map *renames;
    int32_t allow_unused_lib;
} Skl2LowerReq;
Skl2LoweredProg *skl2_lower_unit_req(Skl2Arena *a, Skl2Err *err, const Skl2LowerReq *req);
#define skl2_lower_unit(a, e, u, os, rn, al) \
    skl2_lower_unit_req((a), (e), &(Skl2LowerReq){ (u), (os), (rn), (al) })
Skl2ModelPlan *skl2_resolve_models(Skl2Arena *a, Skl2Err *err, const Skl2Unit *unit,
    const char **model_names, size_t model_count);
typedef struct {
    const Skl2Map *table;
    const char *name;
    const char *version;
    const char *kind;
} Skl2VerReq;
const char *skl2_resolve_ver_req(Skl2Err *err, const Skl2VerReq *req, void **out_obj);
#define skl2_resolve_version(e, t, n, v, k, o) \
    skl2_resolve_ver_req((e), &(Skl2VerReq){ (t), (n), (v), (k) }, (o))
typedef struct {
    const Skl2Unit *unit;
    const char **prim_specs;
    size_t spec_count;
    const Skl2Map *avail;
    Skl2Map *out_picked;
} Skl2PrimSelReq;
void skl2_select_prim_req(Skl2Arena *a, Skl2Err *err, const Skl2PrimSelReq *req);
#define skl2_select_primitive_kernels(a, e, u, ps, sc, av, op) \
    skl2_select_prim_req((a), (e), &(Skl2PrimSelReq){ (u), (ps), (sc), (av), (op) })
void skl2_match_bundle_patterns(const Skl2Map *avail, Skl2KvVal *const *patterns,
    size_t pat_count, Skl2Map *out_picked);
typedef struct {
    const Skl2Unit *unit;
    const char **model_names;
    size_t model_count;
} Skl2LockReq;
void skl2_build_lock_req(Skl2Arena *a, Skl2Err *err, const Skl2LockReq *req, Skl2Buf *out_json);
#define skl2_build_lockfile_json(a, e, u, mn, mc, oj) \
    skl2_build_lock_req((a), (e), &(Skl2LockReq){ (u), (mn), (mc) }, (oj))
void skl2_verify_lockfile(Skl2Arena *a, Skl2Err *err, const Skl2Unit *unit, const char *lock_json_text);
void skl2_emit_plan_json(Skl2Arena *a, const Skl2ModelPlan *plan, Skl2Buf *out_json);
#define skl2_emit_model_plan_json skl2_emit_plan_json
typedef struct {
    const Skl2Unit *unit;
    const char *prim_name;
    const char *version;
    const Skl2ModelPlan *plan;
    const char *fallback_include;
} Skl2PolHdrReq;
void skl2_emit_pol_hdr(Skl2Arena *a, Skl2Err *err, const Skl2PolHdrReq *req, Skl2Buf *out);
#define skl2_emit_policy_header(a, e, u, pn, v, pl, fb, o) \
    skl2_emit_pol_hdr((a), (e), &(Skl2PolHdrReq){ (u), (pn), (v), (pl), (fb) }, (o))
typedef struct {
    Skl2KernelImage *const *images;
    size_t count;
    const Skl2ModelPlan *plan;
    const char *arch;
    const Skl2Unit *unit;
} Skl2CHdrReq;
void skl2_emit_c_hdr(Skl2Arena *a, Skl2Err *err, const Skl2CHdrReq *req, Skl2Buf *out);
#define skl2_emit_c_header(a, e, im, n, pl, ar, u, o) \
    skl2_emit_c_hdr((a), (e), &(Skl2CHdrReq){ (im), (n), (pl), (ar), (u) }, (o))
typedef struct {
    Skl2KernelImage *const *images;
    size_t count;
    const uint8_t *cubin;
    size_t cubin_len;
    const char *manifest;
    size_t manifest_len;
    const char *prefix;
    const char *arch;
} Skl2EmbedHdrReq;
void skl2_emit_embed_hdr(Skl2Arena *a, Skl2Err *err, const Skl2EmbedHdrReq *req, Skl2Buf *out);
#define skl2_emit_embedded_c_header(a, e, im, n, cb, cl, mf, ml, pf, ar, o) \
    skl2_emit_embed_hdr((a), (e), &(Skl2EmbedHdrReq){ (im), (n), (cb), (cl), (mf), (ml), (pf), (ar) }, (o))
void skl2_dump_ir_json(const Skl2LoweredProg *prog, Skl2Buf *out);
Skl2KernelImage **sklc_compile_program(Skl2Arena *a, Skl2Err *err, const Skl2LoweredProg *prog,
	int32_t strict_reg_budget, size_t *out_count);
Skl2KernelImage **sklc_compile_metal_program(Skl2Arena *a, Skl2Err *err, const Skl2LoweredProg *prog, Skl2Buf *out_msl,
	size_t *out_count);
void sklc_build_cubin(Skl2Err *err, Skl2KernelImage *const *images, size_t count, const char *arch, Skl2Buf *out_cubin);
typedef struct {
    Skl2KernelImage *const *images;
    size_t count;
    const uint8_t *cubin;
    size_t cubin_len;
    const char *source_label;
    const uint8_t *source_bytes;
    size_t source_len;
    const char *arch;
} SklcManifestReq;
void sklc_build_manifest_req(const SklcManifestReq *req, Skl2Buf *out_manifest);
#define sklc_build_manifest(im, n, cb, cl, sl, sb, sbl, ar, om) \
    sklc_build_manifest_req(&(SklcManifestReq){ (im), (n), (cb), (cl), (sl), (sb), (sbl), (ar) }, (om))
void sklc_nvrm_short_name(const char *name, char out[65]);
typedef struct {
    Skl2KernelImage *const *images;
    size_t count;
    const uint8_t *cubin;
    size_t cubin_len;
    const char *manifest;
    size_t manifest_len;
    const char *arch;
    const char *prim_name;
    const char *prim_version;
} SklcBundleReq;
void sklc_emit_bundle_req(Skl2Err *err, const SklcBundleReq *req, Skl2Buf *out_bundle);
#define sklc_emit_bundle(er, im, n, cb, cl, mf, ml, ar, pn, pv, ob) \
    sklc_emit_bundle_req((er), &(SklcBundleReq){ (im), (n), (cb), (cl), (mf), (ml), (ar), (pn), (pv) }, (ob))
#endif
