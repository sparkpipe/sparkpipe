#ifndef SPARK_DRAFT_TREE_PACK_H
#define SPARK_DRAFT_TREE_PACK_H

#include <stdint.h>

#include "sparkpipe/spark_draft_bridge.h"
#include "sparkpipe/spark_speculation_tree_frame.h"

#define SPARK_DRAFT_TREE_DEFAULT_MIN_SCORE 0.05f
#define SPARK_DRAFT_TREE_MAX_BRANCH_LENGTH 8u

typedef struct SparkDraftTreeBranch {
  uint32_t fork_step;
  uint32_t length;
  uint32_t tokens[SPARK_DRAFT_TREE_MAX_BRANCH_LENGTH];
  float scores[SPARK_DRAFT_TREE_MAX_BRANCH_LENGTH];
} SparkDraftTreeBranch;

typedef struct SparkDraftTreeRankCtx {
  const SparkDraftTreeBranch *branches;
  uint32_t ranked[SPARK_SPECULATION_TREE_FRAME_MAX_BRANCHES];
  uint32_t ranked_len[SPARK_SPECULATION_TREE_FRAME_MAX_BRANCHES];
  float ranked_expected[SPARK_SPECULATION_TREE_FRAME_MAX_BRANCHES];
  uint32_t used;
} SparkDraftTreeRankCtx;

static inline uint32_t sdt_clamp_trunk(uint32_t *lim, uint32_t trunk) {
  if (*lim > SPARK_SPECULATION_TREE_FRAME_MAX_ROWS) {
    *lim = SPARK_SPECULATION_TREE_FRAME_MAX_ROWS;
  }
  return trunk > *lim - 1u ? *lim - 1u : trunk;
}

static inline void sdt_fill_root(SparkDraftBridgeNode *nodes, uint32_t anchor, uint32_t src_bit) {
  nodes[0].token_id = anchor;
  nodes[0].parent_index = SPARK_DRAFT_BRIDGE_ROOT_PARENT_INDEX;
  nodes[0].depth = 0u;
  nodes[0].source_bit = src_bit;
  nodes[0].score = 1.0f;
}

static inline uint32_t sdt_copy_trunk(SparkDraftBridgeNode *nodes, uint32_t src_bit,
  const uint32_t *tokens, const float *scores, uint32_t trunk) {
  for (uint32_t s = 0u; s < trunk; s++) {
    nodes[s + 1u].token_id = tokens[s];
    nodes[s + 1u].parent_index = s;
    nodes[s + 1u].depth = s + 1u;
    nodes[s + 1u].source_bit = src_bit;
    nodes[s + 1u].score = scores[s];
  }
  return trunk + 1u;
}

static inline float sdt_score_branch(const SparkDraftTreeBranch *b,
  uint32_t gate, float min_score, uint32_t *out_len) {
  uint32_t max_len = b->length;
  uint32_t usable = 0u;
  float path = 1.0f;
  float expected = 0.0f;
  if (max_len > SPARK_DRAFT_TREE_MAX_BRANCH_LENGTH) {
    max_len = SPARK_DRAFT_TREE_MAX_BRANCH_LENGTH;
  }
  if (max_len > gate - b->fork_step) {
    max_len = gate - b->fork_step;
  }
  for (uint32_t k = 0u; k < max_len; k++) {
    const float sc = b->scores[k];
    if (!(sc >= min_score)) {
      break;
    }
    path *= sc < 1.0f ? sc : 1.0f;
    expected += path;
    usable++;
  }
  *out_len = usable;
  return expected;
}

static inline uint32_t sdt_beats(const SparkDraftTreeRankCtx *ctx,
  uint32_t pos, float exp_val, uint32_t fork_step) {
  if (exp_val > ctx->ranked_expected[pos - 1u]) {
    return 1u;
  }
  if (exp_val == ctx->ranked_expected[pos - 1u]) {
    return fork_step < ctx->branches[ctx->ranked[pos - 1u]].fork_step;
  }
  return 0u;
}

static inline void sdt_insert_rank(SparkDraftTreeRankCtx *ctx,
  uint32_t idx, uint32_t usable, float exp_val) {
  uint32_t pos = ctx->used;
  uint32_t fs = ctx->branches[idx].fork_step;
  while (pos > 0u && sdt_beats(ctx, pos, exp_val, fs)) {
    if (pos < SPARK_SPECULATION_TREE_FRAME_MAX_BRANCHES) {
      ctx->ranked[pos] = ctx->ranked[pos - 1u];
      ctx->ranked_len[pos] = ctx->ranked_len[pos - 1u];
      ctx->ranked_expected[pos] = ctx->ranked_expected[pos - 1u];
    }
    pos--;
  }
  if (pos < SPARK_SPECULATION_TREE_FRAME_MAX_BRANCHES) {
    ctx->ranked[pos] = idx;
    ctx->ranked_len[pos] = usable;
    ctx->ranked_expected[pos] = exp_val;
    if (ctx->used < SPARK_SPECULATION_TREE_FRAME_MAX_BRANCHES) {
      ctx->used++;
    }
  }
}

static inline uint32_t sdt_branch_ok(const SparkDraftTreeBranch *b,
  uint32_t trunk, const uint32_t *tokens, float min_score) {
  if (b->fork_step >= trunk || b->length == 0u) {
    return 0u;
  }
  if (b->tokens[0] == tokens[b->fork_step]) {
    return 0u;
  }
  return b->scores[0] >= min_score ? 1u : 0u;
}

static inline void sdt_rank_all(SparkDraftTreeRankCtx *ctx,
  uint32_t bcnt, uint32_t trunk, const uint32_t *tokens, float min_score) {
  uint32_t gate = ctx->used;
  ctx->used = 0u;
  for (uint32_t i = 0u; i < bcnt; i++) {
    const SparkDraftTreeBranch *b = &ctx->branches[i];
    uint32_t usable = 0u;
    if (!sdt_branch_ok(b, trunk, tokens, min_score)) {
      continue;
    }
    float ev = sdt_score_branch(b, gate, min_score, &usable);
    if (usable > 0u) {
      sdt_insert_rank(ctx, i, usable, ev);
    }
  }
}

static inline uint32_t sdt_has_dup(const SparkDraftBridgeNode *nodes,
  uint32_t start, uint32_t count, uint32_t parent, uint32_t tok) {
  for (uint32_t p = start; p < count; p++) {
    if (nodes[p].parent_index == parent && nodes[p].token_id == tok) {
      return 1u;
    }
  }
  return 0u;
}

static inline uint32_t sdt_emit_one(SparkDraftBridgeNode *nodes,
  const SparkDraftTreeBranch *b, uint32_t count, uint32_t lim_len, uint32_t src_bit) {
  uint32_t parent = b->fork_step;
  for (uint32_t k = 0u; k < lim_len; k++) {
    nodes[count].token_id = b->tokens[k];
    nodes[count].parent_index = parent;
    nodes[count].depth = b->fork_step + 1u + k;
    nodes[count].source_bit = src_bit;
    nodes[count].score = b->scores[k];
    parent = count;
    count++;
  }
  return count;
}

static inline uint32_t sdt_emit_all(const SparkDraftTreeRankCtx *ctx,
  SparkDraftBridgeNode *nodes, uint32_t count, uint32_t lim, uint32_t src_bit) {
  uint32_t emitted = 0u;
  uint32_t start = count;
  for (uint32_t i = 0u; i < ctx->used && count < lim; i++) {
    if (emitted >= SPARK_SPECULATION_TREE_FRAME_MAX_BRANCHES) {
      break;
    }
    const SparkDraftTreeBranch *b = &ctx->branches[ctx->ranked[i]];
    if (sdt_has_dup(nodes, start, count, b->fork_step, b->tokens[0])) {
      continue;
    }
    uint32_t rem = lim - count;
    uint32_t len = ctx->ranked_len[i] < rem ? ctx->ranked_len[i] : rem;
    count = sdt_emit_one(nodes, b, count, len, src_bit);
    emitted++;
  }
  return count;
}

static inline void sdt_insert_alt(SparkDraftTreeBranch *cands,
  uint32_t *used, uint32_t step, uint32_t tok, float sc) {
  uint32_t pos = *used;
  while (pos > 0u && sc > cands[pos - 1u].scores[0]) {
    if (pos < SPARK_SPECULATION_TREE_FRAME_MAX_BRANCHES) {
      cands[pos] = cands[pos - 1u];
    }
    pos--;
  }
  if (pos < SPARK_SPECULATION_TREE_FRAME_MAX_BRANCHES) {
    cands[pos].fork_step = step;
    cands[pos].length = 1u;
    cands[pos].tokens[0] = tok;
    cands[pos].scores[0] = sc;
    if (*used < SPARK_SPECULATION_TREE_FRAME_MAX_BRANCHES) {
      (*used)++;
    }
  }
}

typedef struct SparkDraftBranchesReq {
  const uint32_t *tokens;
  const float *scores;
  const SparkDraftTreeBranch *branches;
  SparkDraftBridgeNode *nodes;
  uint32_t anchor_token_id;
  uint32_t source_bit;
  uint32_t branch_count;
  uint32_t trunk;
  uint32_t requested_depth;
  uint32_t node_limit;
  float min_score;
} SparkDraftBranchesReq;

typedef struct SparkDraftAltsReq {
  const uint32_t *tokens;
  const float *scores;
  const uint32_t *alt_tokens;
  const float *alt_scores;
  SparkDraftBridgeNode *nodes;
  uint32_t anchor_token_id;
  uint32_t source_bit;
  uint32_t trunk;
  uint32_t requested_depth;
  uint32_t node_limit;
  float min_score;
} SparkDraftAltsReq;

static inline uint32_t SparkDraftPackBranchesReq(const SparkDraftBranchesReq *r) {
  uint32_t lim = r->node_limit;
  if (lim == 0u) {
    return 0u;
  }
  uint32_t tr = sdt_clamp_trunk(&lim, r->trunk);
  sdt_fill_root(r->nodes, r->anchor_token_id, r->source_bit);
  uint32_t count = sdt_copy_trunk(r->nodes, r->source_bit, r->tokens, r->scores, tr);
  uint32_t gate = r->requested_depth > tr ? r->requested_depth : tr;
  if (r->branches == 0 || r->branch_count == 0u || lim <= gate + 1u) {
    return count;
  }
  SparkDraftTreeRankCtx ctx;
  ctx.branches = r->branches;
  ctx.used = gate;
  sdt_rank_all(&ctx, r->branch_count, tr, r->tokens, r->min_score);
  return sdt_emit_all(&ctx, r->nodes, count, lim, r->source_bit);
}

#ifndef __cplusplus
#define SparkDraftTreePackBranches(anc, src, tok, sc, br, bc, tr, req, lim, ms, nd) \
  SparkDraftPackBranchesReq(&(const SparkDraftBranchesReq){ \
    (tok), (sc), (br), (nd), (anc), (src), (bc), (tr), (req), (lim), (ms)})
#endif

typedef struct SparkDraftAltCtx {
  const uint32_t *tokens;
  const uint32_t *alt_tokens;
  const float *alt_scores;
  uint32_t cap_tr;
  float min_score;
} SparkDraftAltCtx;

static inline uint32_t sdt_gather_alts(SparkDraftTreeBranch *cands, const SparkDraftAltCtx *a) {
  uint32_t used = 0u;
  for (uint32_t s = 0u; s < a->cap_tr; s++) {
    if (a->alt_tokens[s] != a->tokens[s] && a->alt_scores[s] >= a->min_score) {
      sdt_insert_alt(cands, &used, s, a->alt_tokens[s], a->alt_scores[s]);
    }
  }
  return used;
}

static inline uint32_t SparkDraftPackAltsReq(const SparkDraftAltsReq *r) {
  SparkDraftTreeBranch cands[SPARK_SPECULATION_TREE_FRAME_MAX_BRANCHES];
  uint32_t used = 0u;
  uint32_t lim = r->node_limit;
  if (lim == 0u) {
    return 0u;
  }
  uint32_t cap_tr = sdt_clamp_trunk(&lim, r->trunk);
  uint32_t gate = r->requested_depth > cap_tr ? r->requested_depth : cap_tr;
  if (r->alt_tokens != 0 && r->alt_scores != 0 && lim > gate + 1u) {
    SparkDraftAltCtx ac = {r->tokens, r->alt_tokens, r->alt_scores, cap_tr, r->min_score};
    used = sdt_gather_alts(cands, &ac);
  }
  SparkDraftBranchesReq br = {
    r->tokens, r->scores, cands, r->nodes, r->anchor_token_id,
    r->source_bit, used, r->trunk, r->requested_depth, r->node_limit, r->min_score
  };
  return SparkDraftPackBranchesReq(&br);
}

#ifndef __cplusplus
#define SparkDraftTreePack(anc, src, tok, sc, at, as, tr, req, lim, ms, nd) \
  SparkDraftPackAltsReq(&(const SparkDraftAltsReq){ \
    (tok), (sc), (at), (as), (nd), (anc), (src), (tr), (req), (lim), (ms)})
#endif

#endif
