#ifndef SKL2_PARSE_PRIV_H
#define SKL2_PARSE_PRIV_H

#include "skl2_common.h"

typedef struct Skl2Parser {
    Skl2Arena *a;
    Skl2Err *err;
    const Skl2Tok *toks;
    size_t count;
    size_t idx;
    const char *file;
    uint32_t depth;
} Skl2Parser;

typedef struct Skl2LoadCtx {
    Skl2Arena *a;
    Skl2Err *err;
    Skl2Unit *merged;
    Skl2Map *visited;
    Skl2Map *seen_k;
    const char **roots;
    size_t root_count;
} Skl2LoadCtx;

typedef struct Skl2ImportLoc {
    const char *path;
    const char *from_dir;
    const char *from_file;
    int32_t from_line;
} Skl2ImportLoc;

void skl2_p_enter(Skl2Parser *p, int32_t ln);
void skl2_p_leave(Skl2Parser *p);
const Skl2Tok *skl2_p_cur(Skl2Parser *p);
int32_t skl2_p_is(Skl2Parser *p, Skl2TokKind kind, const char *val);
const Skl2Tok *skl2_p_eat_any(Skl2Parser *p);
const Skl2Tok *skl2_p_eat(Skl2Parser *p, Skl2TokKind kind, const char *val);
const Skl2Tok *skl2_p_eat_word(Skl2Parser *p);
int32_t skl2_p_match(Skl2Parser *p, Skl2TokKind kind, const char *val);
const char *skl2_unquote_tok(Skl2Arena *a, const char *s);
void *skl2_copy_ptrs(Skl2Arena *a, Skl2Vec *v, size_t *out_n);
void *skl2_copy_structs(Skl2Arena *a, Skl2Vec *v, size_t sz, size_t *out_n);
Skl2Expr *skl2_new_expr(Skl2Arena *a, Skl2ExprKind kind);
Skl2KvVal *skl2_new_kv(Skl2Arena *a, Skl2KvKind kind);
Skl2Stmt *skl2_new_stmt(Skl2Arena *a, Skl2StmtKind kind, int32_t line);
Skl2Expr *skl2_parse_bin(Skl2Parser *p, int32_t lvl);
Skl2Expr *skl2_parse_expr(Skl2Parser *p);
const char *skl2_parse_dotted_name(Skl2Parser *p);
void skl2_parse_versioned_ref(Skl2Parser *p, const char **out_name, const char **out_ver);
Skl2KvBlock *skl2_parse_kv_block(Skl2Parser *p);
Skl2Map *skl2_get_ver_map(Skl2Arena *a, Skl2Map *table, const char *name);

#endif
