#pragma once

#include "skl2_common.h"

typedef struct Skl2Parser {
    Skl2Arena *a;
    Skl2Err *err;
    sk_ct8 *toks;
    size_t count, idx;
    sk_ch *file;
    uint32_t depth;
} Skl2Parser;
typedef Skl2Parser *sk_skl2parser_p;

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

void skl2_p_enter(sk_skl2parser_p , int32_t);
void skl2_p_leave(sk_skl2parser_p);
sk_ctkp skl2_p_cur(sk_skl2parser_p);
int32_t skl2_p_is(sk_skl2parser_p , Skl2TokKind, sk_cstr);
sk_ctkp skl2_p_eat_any(sk_skl2parser_p);
sk_ctkp skl2_p_eat(sk_skl2parser_p , Skl2TokKind, sk_cstr);
sk_ctkp skl2_p_eat_word(sk_skl2parser_p);
int32_t skl2_p_match(sk_skl2parser_p , Skl2TokKind, sk_cstr);
sk_cstr skl2_unquote_tok(sk_arp , sk_cstr);
sk_vp skl2_copy_ptrs(sk_arp , sk_vcp , sk_szp);
sk_vp skl2_copy_structs(sk_arp , sk_vcp , size_t, sk_szp);
sk_exp skl2_new_expr(sk_arp , Skl2ExprKind);
sk_kvp skl2_new_kv(sk_arp , Skl2KvKind);
sk_stp skl2_new_stmt(sk_arp , Skl2StmtKind, int32_t);
sk_exp skl2_parse_bin(sk_skl2parser_p , int32_t);
sk_exp skl2_parse_expr(sk_skl2parser_p);
sk_cstr skl2_parse_dotted_name(sk_skl2parser_p);
void skl2_parse_versioned_ref(sk_skl2parser_p , sk_cstrp , sk_cstrp);
sk_kbp skl2_parse_kv_block(sk_skl2parser_p);
sk_mpp skl2_get_ver_map(sk_arp , sk_mpp , sk_cstr);

