typedef struct {
    Skl2Arena *a;
    const Skl2Map *env;
    char *errbuf;
    size_t errcap;
    uint32_t depth;
} MetaEvalCtx;

static int32_t eval_meta_ctx(const MetaEvalCtx *ctx, const Skl2Expr *e, Skl2MetaVal *out);

static int32_t meta_set_err(const MetaEvalCtx *ctx, const char *msg) {
    if (ctx->errbuf != NULL) {
        snprintf(ctx->errbuf, ctx->errcap, "%s", msg);
    }
    return 0;
}

static int32_t meta_set_err_op(const MetaEvalCtx *ctx, const char *prefix, const char *op) {
    if (ctx->errbuf != NULL) {
        snprintf(ctx->errbuf, ctx->errcap, "%s%s", prefix, op);
    }
    return 0;
}

static uint8_t meta_in_reg32_range(int64_t v) {
    return (uint8_t)(v >= -0x80000000ll && v <= 0xFFFFFFFFll);
}

static uint8_t meta_is_u_pair(const Skl2MetaVal *lv, const Skl2MetaVal *rv) {
    uint8_t lu = (uint8_t)(lv->is_u64 || lv->explicit_u);
    uint8_t ru = (uint8_t)(rv->is_u64 || rv->explicit_u);
    return (uint8_t)(lu || ru);
}

static int32_t meta_store_u64(Skl2MetaVal *out, uint64_t u, uint8_t is_u) {
    out->ival = (int64_t)u;
    out->is_u64 = (uint8_t)(is_u && u > (uint64_t)INT64_MAX);
    return 1;
}

static double meta_to_double(const Skl2MetaVal *v) {
    if (v->kind == META_FLOAT) {
        return v->fval;
    }
    if (v->is_u64) {
        return (double)(uint64_t)v->ival;
    }
    return (double)v->ival;
}

static int32_t eval_meta_ident(const MetaEvalCtx *ctx, const char *name, Skl2MetaVal *out) {
    Skl2MetaVal *v = NULL;
    if (ctx->env != NULL) {
        v = (Skl2MetaVal *)skl2_map_get(ctx->env, name);
    }
    if (v != NULL && v->kind != META_NONE) {
        *out = *v;
        return 1;
    }
    return meta_set_err_op(ctx, "not const: ", name);
}

static int32_t eval_meta_field(const MetaEvalCtx *ctx, const Skl2Expr *e, Skl2MetaVal *out) {
    Skl2MetaVal base;
    if (!eval_meta_ctx(ctx, e->a, &base)) {
        return 0;
    }
    if (base.kind == META_DICT && base.dict != NULL) {
        Skl2MetaVal *fv = (Skl2MetaVal *)skl2_map_get(base.dict, e->sval);
        if (fv != NULL && fv->kind != META_NONE) {
            *out = *fv;
            return 1;
        }
    }
    return meta_set_err_op(ctx, "missing field ", e->sval);
}

static int32_t eval_meta_unary(const MetaEvalCtx *ctx, const Skl2Expr *e, Skl2MetaVal *out) {
    Skl2MetaVal v;
    if (!eval_meta_ctx(ctx, e->a, &v)) {
        return 0;
    }
    if (strcmp(e->op, "-") == 0 && v.kind == META_FLOAT) {
        out->kind = META_FLOAT;
        out->fval = -v.fval;
        return 1;
    }
    if (strcmp(e->op, "-") == 0 && v.kind == META_INT) {
        uint64_t neg = 0ull - (uint64_t)v.ival;
        uint8_t is_u = (uint8_t)(v.is_u64 || v.explicit_u);
        uint8_t sign_min = (uint8_t)(neg == 0x8000000000000000ull && !v.explicit_u);
        out->kind = META_INT;
        out->ival = (int64_t)neg;
        out->explicit_u = v.explicit_u;
        out->is_u64 = sign_min ? 0u : (uint8_t)(is_u && neg > (uint64_t)INT64_MAX);
        return 1;
    }
    if (strcmp(e->op, "~") == 0 && v.kind == META_INT) {
        uint64_t inv = ~(uint64_t)v.ival;
        uint8_t is_u = (uint8_t)(v.is_u64 || v.explicit_u);
        out->kind = META_INT;
        out->explicit_u = v.explicit_u;
        return meta_store_u64(out, inv, is_u);
    }
    if (strcmp(e->op, "!") == 0) {
        out->kind = META_INT;
        out->ival = skl2_meta_truthy(&v) ? 0 : 1;
        return 1;
    }
    return meta_set_err_op(ctx, "bad unary op ", e->op);
}

static int32_t eval_meta_int_cmp(
    const MetaEvalCtx *ctx, int32_t cid, const Skl2MetaVal *lv, const Skl2MetaVal *rv, Skl2MetaVal *out) {
    int64_t x = lv->ival;
    int64_t y = rv->ival;
    uint8_t is_u = meta_is_u_pair(lv, rv);
    out->kind = META_INT;
    if (is_u) {
        out->ival = EVAL_CMP(cid, (uint64_t)x, (uint64_t)y);
        return 1;
    }
    if (meta_in_reg32_range(x) && meta_in_reg32_range(y)) {
        if (EVAL_CMP(cid, x, y) != EVAL_CMP(cid, (int32_t)(uint32_t)x, (int32_t)(uint32_t)y)) {
            if (ctx->errbuf != NULL) {
                snprintf(ctx->errbuf, ctx->errcap,
                    "comparing %" PRId64 " with %" PRId64 " disagrees on 32-bit registers", x, y);
            }
            return 0;
        }
    }
    out->ival = EVAL_CMP(cid, x, y);
    return 1;
}

static int32_t eval_meta_int_div(
    const MetaEvalCtx *ctx, int64_t x, int64_t y, uint8_t is_u, Skl2MetaVal *out) {
    uint64_t u = 0;
    if (y == 0) {
        return meta_set_err(ctx, "division by zero");
    }
    if (is_u) {
        u = (uint64_t)x / (uint64_t)y;
    } else if (x == INT64_MIN && y == -1) {
        u = (uint64_t)INT64_MIN;
    } else {
        u = (uint64_t)(x / y);
    }
    return meta_store_u64(out, u, is_u);
}

static int32_t eval_meta_int_shift(
    const MetaEvalCtx *ctx, const char *op, const Skl2MetaVal *lv, const Skl2MetaVal *rv, Skl2MetaVal *out) {
    int64_t x = lv->ival;
    int64_t y = rv->ival;
    uint8_t lv_u = (uint8_t)(lv->is_u64 || lv->explicit_u);
    uint64_t u = 0;
    if (rv->is_u64 || y < 0 || y >= 64) {
        return meta_set_err(ctx, "invalid shift");
    }
    if (op[0] == '<') {
        u = (uint64_t)x << (uint32_t)y;
    } else if (lv_u) {
        u = (uint64_t)x >> (uint32_t)y;
    } else {
        u = (uint64_t)(x >> (uint32_t)y);
    }
    out->explicit_u = lv_u;
    return meta_store_u64(out, u, lv_u);
}

static int32_t eval_meta_bitwise(const char *op, int64_t x, int64_t y, uint8_t is_u, Skl2MetaVal *out) {
    if (op[0] == '&') {
        out->ival = x & y;
    } else if (op[0] == '|') {
        out->ival = x | y;
    } else {
        out->ival = x ^ y;
    }
    out->is_u64 = (uint8_t)(is_u && (uint64_t)out->ival > (uint64_t)INT64_MAX);
    return 1;
}

static int32_t eval_meta_int_bin(
    const MetaEvalCtx *ctx, const char *op, const Skl2MetaVal *lv, const Skl2MetaVal *rv, Skl2MetaVal *out) {
    int64_t x = lv->ival;
    int64_t y = rv->ival;
    uint8_t is_u = meta_is_u_pair(lv, rv);
    int32_t cid = cmp_op_id(op);
    if (cid >= 0) {
        return eval_meta_int_cmp(ctx, cid, lv, rv, out);
    }
    out->kind = META_INT;
    out->explicit_u = is_u;
    if (strcmp(op, "+") == 0) {
        return meta_store_u64(out, (uint64_t)x + (uint64_t)y, is_u);
    }
    if (strcmp(op, "-") == 0) {
        return meta_store_u64(out, (uint64_t)x - (uint64_t)y, is_u);
    }
    if (strcmp(op, "*") == 0) {
        return meta_store_u64(out, (uint64_t)x * (uint64_t)y, is_u);
    }
    if (strcmp(op, "/") == 0) {
        return eval_meta_int_div(ctx, x, y, is_u, out);
    }
    if (strcmp(op, "<<") == 0 || strcmp(op, ">>") == 0) {
        return eval_meta_int_shift(ctx, op, lv, rv, out);
    }
    if (strcmp(op, "&") == 0 || strcmp(op, "|") == 0 || strcmp(op, "^") == 0) {
        return eval_meta_bitwise(op, x, y, is_u, out);
    }
    return 0;
}

static int32_t eval_meta_float_bin(
    const MetaEvalCtx *ctx, const char *op, const Skl2MetaVal *lv, const Skl2MetaVal *rv, Skl2MetaVal *out) {
    double x = meta_to_double(lv);
    double y = meta_to_double(rv);
    int32_t cid = cmp_op_id(op);
    if (cid >= 0) {
        out->kind = META_INT;
        out->ival = EVAL_CMP(cid, x, y);
        return 1;
    }
    out->kind = META_FLOAT;
    if (strcmp(op, "+") == 0) {
        out->fval = x + y;
    } else if (strcmp(op, "-") == 0) {
        out->fval = x - y;
    } else if (strcmp(op, "*") == 0) {
        out->fval = x * y;
    } else if (strcmp(op, "/") == 0) {
        if (y == 0.0) {
            return meta_set_err(ctx, "division by zero");
        }
        out->fval = x / y;
    } else {
        return 0;
    }
    if (!isfinite(out->fval) || fabs(out->fval) > (double)FLT_MAX) {
        return meta_set_err(ctx, "float overflow");
    }
    return 1;
}

static int32_t eval_meta_logic(
    const MetaEvalCtx *ctx, const Skl2Expr *e, const Skl2MetaVal *lv, Skl2MetaVal *out) {
    Skl2MetaVal rv;
    uint8_t is_or = (uint8_t)(e->op[0] == '|');
    out->kind = META_INT;
    if ((skl2_meta_truthy(lv) != 0) == is_or) {
        out->ival = is_or;
        return 1;
    }
    if (!eval_meta_ctx(ctx, e->b, &rv)) {
        return 0;
    }
    out->ival = skl2_meta_truthy(&rv) ? 1 : 0;
    return 1;
}

static int32_t eval_meta_str_bin(
    const MetaEvalCtx *ctx, const char *op, const Skl2MetaVal *lv, const Skl2MetaVal *rv, Skl2MetaVal *out) {
    if (strcmp(op, "==") == 0 || strcmp(op, "!=") == 0) {
        out->kind = META_INT;
        out->ival = (strcmp(lv->sval, rv->sval) == 0) ^ (op[0] == '!');
        return 1;
    }
    return meta_set_err_op(ctx, "bad string op ", op);
}

static int32_t eval_meta_bin(const MetaEvalCtx *ctx, const Skl2Expr *e, Skl2MetaVal *out) {
    Skl2MetaVal lv;
    Skl2MetaVal rv;
    uint8_t is_num_l = 0;
    uint8_t is_num_r = 0;
    if (!eval_meta_ctx(ctx, e->a, &lv)) {
        return 0;
    }
    if (strcmp(e->op, "&&") == 0 || strcmp(e->op, "||") == 0) {
        return eval_meta_logic(ctx, e, &lv, out);
    }
    if (!eval_meta_ctx(ctx, e->b, &rv)) {
        return 0;
    }
    if (lv.kind == META_STR && rv.kind == META_STR) {
        return eval_meta_str_bin(ctx, e->op, &lv, &rv, out);
    }
    if (lv.kind == META_INT && rv.kind == META_INT) {
        return eval_meta_int_bin(ctx, e->op, &lv, &rv, out);
    }
    is_num_l = (uint8_t)(lv.kind == META_INT || lv.kind == META_FLOAT);
    is_num_r = (uint8_t)(rv.kind == META_INT || rv.kind == META_FLOAT);
    if (is_num_l && is_num_r) {
        return eval_meta_float_bin(ctx, e->op, &lv, &rv, out);
    }
    return meta_set_err_op(ctx, "non-const bin op ", e->op);
}

static int32_t eval_meta_compound(const MetaEvalCtx *sub, const Skl2Expr *e, Skl2MetaVal *out) {
    if (e->kind == EXPR_IDENT) {
        return eval_meta_ident(sub, e->sval, out);
    }
    if (e->kind == EXPR_FIELD) {
        return eval_meta_field(sub, e, out);
    }
    if (e->kind == EXPR_UN) {
        return eval_meta_unary(sub, e, out);
    }
    if (e->kind == EXPR_TERNARY) {
        Skl2MetaVal cv;
        if (!eval_meta_ctx(sub, e->a, &cv)) {
            return 0;
        }
        return eval_meta_ctx(sub, skl2_meta_truthy(&cv) ? e->b : e->c, out);
    }
    if (e->kind == EXPR_BIN) {
        return eval_meta_bin(sub, e, out);
    }
    return meta_set_err(sub, "non-const expr");
}

static int32_t eval_meta_ctx(const MetaEvalCtx *ctx, const Skl2Expr *e, Skl2MetaVal *out) {
    memset(out, 0, sizeof(*out));
    if (e == NULL) {
        return meta_set_err(ctx, "null expr");
    }
    if (ctx->depth > SKL2_MAX_AST_DEPTH) {
        return meta_set_err(ctx, "meta expression nesting exceeds 128 levels");
    }
    if (e->kind == EXPR_INT) {
        out->kind = META_INT;
        out->ival = e->ival;
        out->is_u64 = e->is_u64;
        out->explicit_u = e->explicit_u;
        return 1;
    }
    if (e->kind == EXPR_FLOAT) {
        out->kind = META_FLOAT;
        out->fval = e->fval;
        return 1;
    }
    if (e->kind == EXPR_STR) {
        out->kind = META_STR;
        out->sval = e->sval;
        return 1;
    }
    MetaEvalCtx sub = *ctx;
    sub.depth = ctx->depth + 1u;
    return eval_meta_compound(&sub, e, out);
}
