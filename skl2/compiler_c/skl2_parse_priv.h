#ifndef SKL2_PARSE_PRIV_H
#define SKL2_PARSE_PRIV_H

#include "skl2_common.h"

typedef struct Skl2Parser {
    Skl2Arena *a;
    Skl2Err *err;
    sk_ct8 *toks;
    size_t count, idx;
    sk_ch *file;
    uint32_t depth;
} Skl2Parser;

typedef struct Skl2LoadCtx {
    Skl2Arena *a;
    Skl2Err *err;
    Skl2Unit *merged;
    Skl2Map *visited, *seen_k;
    sk_ch **roots;
    size_t root_count;
} Skl2LoadCtx;

typedef struct Skl2ImportLoc {
    sk_ch *path, *from_dir, *from_file;
    int64_t from_line;
} Skl2ImportLoc;

void skl2_p_enter(Skl2Parser *, int32_t);
void skl2_p_leave(Skl2Parser *);
sk_ct8 *skl2_p_cur(Skl2Parser *);
int32_t skl2_p_is(Skl2Parser *, Skl2TokKind, sk_ch *);
sk_ct8 *skl2_p_eat_any(Skl2Parser *);
sk_ct8 *skl2_p_eat(Skl2Parser *, Skl2TokKind, sk_ch *);
sk_ct8 *skl2_p_eat_word(Skl2Parser *);
int32_t skl2_p_match(Skl2Parser *, Skl2TokKind, sk_ch *);
sk_ch *skl2_unquote_tok(Skl2Arena *, sk_ch *);
void *skl2_copy_ptrs(Skl2Arena *, Skl2Vec *, size_t *);
void *skl2_copy_structs(Skl2Arena *, Skl2Vec *, size_t, size_t *);
Skl2Expr *skl2_new_expr(Skl2Arena *, Skl2ExprKind);
Skl2KvVal *skl2_new_kv(Skl2Arena *, Skl2KvKind);
Skl2Stmt *skl2_new_stmt(Skl2Arena *, Skl2StmtKind, int32_t);
Skl2Expr *skl2_parse_bin(Skl2Parser *, int32_t);
Skl2Expr *skl2_parse_expr(Skl2Parser *);
sk_ch *skl2_parse_dotted_name(Skl2Parser *);
void skl2_parse_versioned_ref(Skl2Parser *, sk_ch **, sk_ch **);
Skl2KvBlock *skl2_parse_kv_block(Skl2Parser *);
Skl2Map *skl2_get_ver_map(Skl2Arena *, Skl2Map *, sk_ch *);

#endif
