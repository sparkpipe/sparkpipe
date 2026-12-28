#ifndef SPARK_VERIFY_KSPLIT_DISPATCH_H
#define SPARK_VERIFY_KSPLIT_DISPATCH_H

#include <stddef.h>
#include <stdint.h>

#define SPARK_VERIFY_MAX_ROWS 17u
#define SPARK_VERIFY_MAX_EXPERT_ASSIGNMENTS 272u
#define SPARK_VERIFY_MAX_MOE_TILES 272u
#define SPARK_VERIFY_MAX_MOE_TILE_OFFSETS (SPARK_VERIFY_MAX_MOE_TILES + 1u)
#define SPARK_VERIFY_BRANCH_MIN_CONFIDENCE 0.22f
#define SPARK_VERIFY_TRUNK_MIN_CONFIDENCE 0.08f

typedef enum SparkVerifyDenseKernelId {
    SPARK_VERIFY_DENSE_NONE = 0,
    SPARK_VERIFY_DENSE_M8_KS4_BF16 = 1,
    SPARK_VERIFY_DENSE_M8_KS8_BF16 = 2,
    SPARK_VERIFY_DENSE_M16_KS4_BF16 = 3,
    SPARK_VERIFY_DENSE_M16_KS8_BF16 = 4
} SparkVerifyDenseKernelId;

typedef enum SparkVerifyMoeKernelId {
    SPARK_VERIFY_MOE_NONE = 0,
    SPARK_VERIFY_MOE_M8_KS4_BF16 = 1,
    SPARK_VERIFY_MOE_M8_KS8_BF16 = 2,
    SPARK_VERIFY_MOE_M16_KS4_BF16 = 3,
    SPARK_VERIFY_MOE_M16_KS8_BF16 = 4
} SparkVerifyMoeKernelId;

typedef struct SparkVerifyLaunchDims {
    uint32_t grid_x, grid_y, grid_z, block_x, m_tile, k_splits;
    size_t partial_floats, lock_words;
} SparkVerifyLaunchDims;

typedef struct SparkVerifyDraftNode {
    int32_t token_id, parent_slot;
    uint8_t is_secondary_branch;
    float confidence;
} SparkVerifyDraftNode;

typedef int32_t (*SparkVerifyDenseLaunchFn)(
    SparkVerifyDenseKernelId, const SparkVerifyLaunchDims *,
    const uint16_t *, const uint16_t *, uint16_t *,
    float *, uint32_t *, uint32_t, uint32_t, uint32_t, void *
);

typedef int32_t (*SparkVerifyMoeLaunchFn)(
    SparkVerifyMoeKernelId, const SparkVerifyLaunchDims *,
    const uint16_t *, const uint16_t *, const uint32_t *, const uint32_t *, const uint32_t *,
    uint16_t *, float *, uint32_t *, uint32_t, uint32_t, uint32_t, void *
);

typedef struct SparkVerifyDispatchArgs {
    uint32_t commit, sequences, m_rows, n_dim, k_dim, num_assignments;
    const uint32_t *sorted_expert_ids, *sorted_token_rows;
    const uint16_t *weight_bf16, *act_bf16;
    uint16_t *out_bf16;
    uint32_t *dev_expert_ids, *dev_tile_offsets, *dev_token_rows;
    float *partial_f32;
    size_t partial_cap_floats, lock_cap_words;
    uint32_t *split_locks;
    SparkVerifyDenseLaunchFn dense_fn;
    SparkVerifyMoeLaunchFn moe_fn;
    void *stream_ctx;
} SparkVerifyDispatchArgs;

typedef struct SparkVerifyFilterArgs {
    const SparkVerifyDraftNode *in_nodes;
    uint32_t in_count, max_verify_rows;
    float trunk_min_conf, branch_min_conf;
    SparkVerifyDraftNode *out_nodes;
} SparkVerifyFilterArgs;

static inline int32_t SparkVerifyIsRowInvariant(uint32_t commit, uint32_t sequences, uint32_t m_rows) {
    return (commit == 0u && sequences >= 1u && sequences < 8u &&
            m_rows >= 1u && m_rows <= SPARK_VERIFY_MAX_ROWS) ? 1 : 0;
}

static inline int32_t SparkVerifyIsSingleSpec(uint32_t commit, uint32_t sequences, uint32_t m_rows) {
    return (commit == 0u && sequences == 1u && m_rows >= 2u && m_rows <= SPARK_VERIFY_MAX_ROWS) ? 1 : 0;
}

static inline uint32_t SparkVerifySelectKSplits(uint32_t n_dim) {
    return (n_dim <= 1024u) ? 8u : 4u;
}

static inline uint32_t SparkVerifySelectMTile(uint32_t m_rows) {
    return (m_rows <= 8u) ? 8u : 16u;
}

static inline const char *SparkVerifyDenseSymbolName(SparkVerifyDenseKernelId kid) {
    switch (kid) {
        case SPARK_VERIFY_DENSE_M8_KS4_BF16:  return "verify_mma_m8_ks4_bf16";
        case SPARK_VERIFY_DENSE_M8_KS8_BF16:  return "verify_mma_m8_ks8_bf16";
        case SPARK_VERIFY_DENSE_M16_KS4_BF16: return "verify_mma_m16_ks4_bf16";
        case SPARK_VERIFY_DENSE_M16_KS8_BF16: return "verify_mma_m16_ks8_bf16";
        default:                              return NULL;
    }
}

static inline const char *SparkVerifyMoeSymbolName(SparkVerifyMoeKernelId kid) {
    switch (kid) {
        case SPARK_VERIFY_MOE_M8_KS4_BF16:  return "verify_moe_m8_ks4_bf16";
        case SPARK_VERIFY_MOE_M8_KS8_BF16:  return "verify_moe_m8_ks8_bf16";
        case SPARK_VERIFY_MOE_M16_KS4_BF16: return "verify_moe_m16_ks4_bf16";
        case SPARK_VERIFY_MOE_M16_KS8_BF16: return "verify_moe_m16_ks8_bf16";
        default:                            return NULL;
    }
}

static inline int32_t SparkVerifyBuffersReady(const SparkVerifyDispatchArgs *a, const SparkVerifyLaunchDims *d) {
    if (!a->partial_f32 || !a->split_locks) {
        return 0;
    }
    return (a->partial_cap_floats >= d->partial_floats && a->lock_cap_words >= d->lock_words) ? 1 : 0;
}

static inline int32_t SparkVerifySetDims(
    const SparkVerifyDispatchArgs *a,
    uint32_t gy,
    SparkVerifyLaunchDims *out
) {
    uint32_t ks = SparkVerifySelectKSplits(a->n_dim);
    uint32_t mt = SparkVerifySelectMTile(a->m_rows);
    size_t blocks;
    if (a->k_dim < (ks * 32u)) {
        return -1;
    }
    out->grid_x = (a->n_dim + 63u) >> 6;
    out->grid_y = gy ? gy : ((mt == 8u) ? ((a->m_rows + 7u) >> 3) : ((a->m_rows + 15u) >> 4));
    out->grid_z = ks;
    out->block_x = 128u;
    out->m_tile = mt;
    out->k_splits = ks;
    blocks = (size_t)out->grid_x * (size_t)out->grid_y;
    out->partial_floats = blocks * (size_t)ks * 1024u;
    out->lock_words = blocks;
    return 0;
}

static inline SparkVerifyDenseKernelId SparkVerifyPlanDense(
    const SparkVerifyDispatchArgs *a,
    SparkVerifyLaunchDims *out_dims
) {
    if (!a || !out_dims || !SparkVerifyIsRowInvariant(a->commit, a->sequences, a->m_rows)) {
        return SPARK_VERIFY_DENSE_NONE;
    }
    if (a->n_dim == 0u || (a->k_dim & 31u) != 0u || SparkVerifySetDims(a, 0u, out_dims) != 0) {
        return SPARK_VERIFY_DENSE_NONE;
    }
    if (out_dims->m_tile == 8u) {
        return (out_dims->k_splits == 8u) ? SPARK_VERIFY_DENSE_M8_KS8_BF16 : SPARK_VERIFY_DENSE_M8_KS4_BF16;
    }
    return (out_dims->k_splits == 8u) ? SPARK_VERIFY_DENSE_M16_KS8_BF16 : SPARK_VERIFY_DENSE_M16_KS4_BF16;
}

static inline int32_t SparkVerifyDispatchDense(const SparkVerifyDispatchArgs *a) {
    SparkVerifyLaunchDims d;
    SparkVerifyDenseKernelId kid = SparkVerifyPlanDense(a, &d);
    if (kid == SPARK_VERIFY_DENSE_NONE || !a->dense_fn || !a->weight_bf16) {
        return -1;
    }
    if (!a->act_bf16 || !a->out_bf16) {
        return -1;
    }
    if (!SparkVerifyBuffersReady(a, &d)) {
        return -2;
    }
    return a->dense_fn(
        kid, &d, a->weight_bf16, a->act_bf16, a->out_bf16,
        a->partial_f32, a->split_locks, a->m_rows, a->n_dim, a->k_dim, a->stream_ctx
    );
}

static inline int32_t SparkVerifyMoePackOk(const SparkVerifyDispatchArgs *a, uint32_t m_tile) {
    if (!a || !a->sorted_expert_ids || !a->sorted_token_rows) {
        return 0;
    }
    if (!a->dev_expert_ids || !a->dev_tile_offsets || !a->dev_token_rows) {
        return 0;
    }
    if (a->num_assignments == 0u || a->num_assignments > SPARK_VERIFY_MAX_EXPERT_ASSIGNMENTS) {
        return 0;
    }
    if (m_tile != 8u && m_tile != 16u) {
        return 0;
    }
    for (uint32_t j = 0u; j < a->num_assignments; ++j) {
        if (a->sorted_token_rows[j] >= a->m_rows) {
            return 0;
        }
    }
    return 1;
}

static inline uint32_t SparkVerifyPackMoeTiles(const SparkVerifyDispatchArgs *a, uint32_t m_tile) {
    uint32_t tiles = 0u, idx = 0u;
    if (!SparkVerifyMoePackOk(a, m_tile)) {
        return 0u;
    }
    a->dev_tile_offsets[0] = 0u;
    while (idx < a->num_assignments) {
        uint32_t eid = a->sorted_expert_ids[idx], re = idx + 1u;
        while (re < a->num_assignments && a->sorted_expert_ids[re] == eid && (re - idx) < m_tile) {
            re++;
        }
        if (tiles >= SPARK_VERIFY_MAX_MOE_TILES) {
            return 0u;
        }
        for (uint32_t j = idx; j < re; ++j) {
            a->dev_token_rows[j] = a->sorted_token_rows[j];
        }
        a->dev_expert_ids[tiles++] = eid;
        a->dev_tile_offsets[tiles] = re;
        idx = re;
    }
    return tiles;
}

static inline int32_t SparkVerifyDispatchMoe(const SparkVerifyDispatchArgs *a) {
    SparkVerifyLaunchDims d;
    SparkVerifyMoeKernelId kid;
    uint32_t nt;
    if (!a || !a->moe_fn || !SparkVerifyIsRowInvariant(a->commit, a->sequences, a->m_rows)) {
        return -1;
    }
    if (a->n_dim == 0u || (a->k_dim & 31u) != 0u || !a->weight_bf16) {
        return -1;
    }
    if (!a->act_bf16 || !a->out_bf16) {
        return -1;
    }
    nt = SparkVerifyPackMoeTiles(a, SparkVerifySelectMTile(a->m_rows));
    if (nt == 0u || SparkVerifySetDims(a, nt, &d) != 0) {
        return -1;
    }
    if (!SparkVerifyBuffersReady(a, &d)) {
        return -2;
    }
    if (d.m_tile == 8u) {
        kid = (d.k_splits == 8u) ? SPARK_VERIFY_MOE_M8_KS8_BF16 : SPARK_VERIFY_MOE_M8_KS4_BF16;
    } else {
        kid = (d.k_splits == 8u) ? SPARK_VERIFY_MOE_M16_KS8_BF16 : SPARK_VERIFY_MOE_M16_KS4_BF16;
    }
    return a->moe_fn(
        kid, &d, a->weight_bf16, a->act_bf16,
        a->dev_expert_ids, a->dev_tile_offsets, a->dev_token_rows,
        a->out_bf16, a->partial_f32, a->split_locks, nt, a->n_dim, a->k_dim, a->stream_ctx
    );
}

static inline int32_t SparkVerifyKeepDraft(
    const SparkVerifyDraftNode *cur,
    uint32_t i,
    float req,
    int32_t *slot_remap
) {
    int32_t parent = -1;
    if (cur->token_id < 0 || cur->confidence < req) {
        return -2;
    }
    if (cur->parent_slot >= 0) {
        if ((uint32_t)cur->parent_slot >= i || slot_remap[cur->parent_slot] < 0) {
            return -2;
        }
        parent = slot_remap[cur->parent_slot];
    }
    return parent;
}

static inline uint32_t SparkVerifyFilterDrafts(const SparkVerifyFilterArgs *args) {
    int32_t slot_remap[SPARK_VERIFY_MAX_ROWS];
    uint32_t kept = 0u, cap;
    float tf, bf;
    if (!args || !args->in_nodes || !args->out_nodes) {
        return 0u;
    }
    cap = (args->max_verify_rows > SPARK_VERIFY_MAX_ROWS) ? SPARK_VERIFY_MAX_ROWS : args->max_verify_rows;
    if (args->in_count == 0u || cap == 0u) {
        return 0u;
    }
    tf = (args->trunk_min_conf > 0.0f) ? args->trunk_min_conf : SPARK_VERIFY_TRUNK_MIN_CONFIDENCE;
    bf = (args->branch_min_conf >= SPARK_VERIFY_BRANCH_MIN_CONFIDENCE)
        ? args->branch_min_conf : SPARK_VERIFY_BRANCH_MIN_CONFIDENCE;
    for (uint32_t i = 0u; i < SPARK_VERIFY_MAX_ROWS; ++i) {
        slot_remap[i] = -2;
    }
    for (uint32_t i = 0u; i < args->in_count && i < SPARK_VERIFY_MAX_ROWS; ++i) {
        SparkVerifyDraftNode cur = args->in_nodes[i];
        int32_t parent = SparkVerifyKeepDraft(&cur, i, cur.is_secondary_branch ? bf : tf, slot_remap);
        if (kept >= cap || parent == -2) {
            continue;
        }
        cur.parent_slot = parent;
        slot_remap[i] = (int32_t)kept;
        args->out_nodes[kept++] = cur;
    }
    return kept;
}

#endif
