#ifndef SPARK_VERIFY_KSPLIT_DISPATCH_H
#define SPARK_VERIFY_KSPLIT_DISPATCH_H

#include <stddef.h>
#include <stdint.h>

#define SPARK_VERIFY_MAX_ROWS 17u
#define SPARK_VERIFY_MAX_EXPERT_ASSIGNMENTS 272u
#define SPARK_VERIFY_MAX_MOE_TILES 272u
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
    uint32_t grid_x;
    uint32_t grid_y;
    uint32_t grid_z;
    uint32_t block_x;
    uint32_t m_tile;
    uint32_t k_splits;
    size_t partial_floats;
    size_t lock_words;
} SparkVerifyLaunchDims;

typedef struct SparkVerifyDraftNode {
    int32_t token_id;
    int32_t parent_slot;
    uint8_t is_secondary_branch;
    float confidence;
} SparkVerifyDraftNode;

typedef int (*SparkVerifyDenseLaunchFn)(
    SparkVerifyDenseKernelId kernel_id,
    const SparkVerifyLaunchDims *dims,
    const uint16_t *weight_bf16,
    const uint16_t *act_bf16,
    uint16_t *out_bf16,
    float *partial_f32,
    uint32_t *split_locks,
    uint32_t m_rows,
    uint32_t n_dim,
    uint32_t k_dim,
    void *stream_ctx
);

typedef int (*SparkVerifyMoeLaunchFn)(
    SparkVerifyMoeKernelId kernel_id,
    const SparkVerifyLaunchDims *dims,
    const uint16_t *expert_weights_bf16,
    const uint16_t *act_bf16,
    const uint32_t *expert_ids,
    const uint32_t *tile_offsets,
    const uint32_t *token_rows,
    uint16_t *out_bf16,
    float *partial_f32,
    uint32_t *split_locks,
    uint32_t num_tiles,
    uint32_t n_dim,
    uint32_t k_dim,
    void *stream_ctx
);

static inline int SparkVerifyIsRowInvariant(
    uint32_t commit,
    uint32_t sequences,
    uint32_t m_rows
) {
    return (commit == 0u && sequences >= 1u && sequences < 8u && m_rows >= 1u && m_rows <= SPARK_VERIFY_MAX_ROWS) ? 1 : 0;
}

static inline int SparkVerifyIsSpeculativeB1(
    uint32_t commit,
    uint32_t sequences,
    uint32_t m_rows
) {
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

static inline SparkVerifyDenseKernelId SparkVerifyPlanRowInvariantDense(
    uint32_t commit,
    uint32_t sequences,
    uint32_t m_rows,
    uint32_t n_dim,
    uint32_t k_dim,
    SparkVerifyLaunchDims *out_dims
) {
    uint32_t k_splits;
    uint32_t m_tile;
    uint32_t gx;
    uint32_t gy;
    size_t blocks;
    if (!out_dims || !SparkVerifyIsRowInvariant(commit, sequences, m_rows)) {
        return SPARK_VERIFY_DENSE_NONE;
    }
    if (n_dim == 0u || (k_dim & 31u) != 0u) {
        return SPARK_VERIFY_DENSE_NONE;
    }
    k_splits = SparkVerifySelectKSplits(n_dim);
    if (k_dim < (k_splits * 32u)) {
        return SPARK_VERIFY_DENSE_NONE;
    }
    m_tile = SparkVerifySelectMTile(m_rows);
    gx = (n_dim + 63u) >> 6;
    gy = (m_tile == 8u) ? ((m_rows + 7u) >> 3) : ((m_rows + 15u) >> 4);
    blocks = (size_t)gx * (size_t)gy;
    out_dims->grid_x = gx;
    out_dims->grid_y = gy;
    out_dims->grid_z = k_splits;
    out_dims->block_x = 128u;
    out_dims->m_tile = m_tile;
    out_dims->k_splits = k_splits;
    out_dims->partial_floats = blocks * (size_t)k_splits * 1024u;
    out_dims->lock_words = blocks;
    if (m_tile == 8u) {
        return (k_splits == 8u) ? SPARK_VERIFY_DENSE_M8_KS8_BF16 : SPARK_VERIFY_DENSE_M8_KS4_BF16;
    }
    return (k_splits == 8u) ? SPARK_VERIFY_DENSE_M16_KS8_BF16 : SPARK_VERIFY_DENSE_M16_KS4_BF16;
}

static inline int SparkVerifyDispatchDenseRowInvariant(
    uint32_t commit,
    uint32_t sequences,
    uint32_t m_rows,
    uint32_t n_dim,
    uint32_t k_dim,
    const uint16_t *weight_bf16,
    const uint16_t *act_bf16,
    uint16_t *out_bf16,
    float *partial_f32,
    size_t partial_cap_floats,
    uint32_t *split_locks,
    size_t lock_cap_words,
    SparkVerifyDenseLaunchFn launch_fn,
    void *stream_ctx
) {
    SparkVerifyLaunchDims dims;
    SparkVerifyDenseKernelId kid = SparkVerifyPlanRowInvariantDense(
        commit, sequences, m_rows, n_dim, k_dim, &dims
    );
    if (kid == SPARK_VERIFY_DENSE_NONE || !launch_fn || !weight_bf16 || !act_bf16 || !out_bf16) {
        return -1;
    }
    if (!partial_f32 || !split_locks || partial_cap_floats < dims.partial_floats || lock_cap_words < dims.lock_words) {
        return -2;
    }
    return launch_fn(
        kid, &dims, weight_bf16, act_bf16, out_bf16,
        partial_f32, split_locks, m_rows, n_dim, k_dim, stream_ctx
    );
}

static inline uint32_t SparkVerifyPackMoeTiles(
    const uint32_t *sorted_expert_ids,
    const uint32_t *sorted_token_rows,
    uint32_t num_assignments,
    uint32_t m_tile,
    uint32_t *out_tile_expert_ids,
    uint32_t *out_tile_offsets,
    uint32_t *out_token_rows,
    uint32_t max_tiles
) {
    uint32_t tiles = 0u;
    uint32_t idx = 0u;
    if (!sorted_expert_ids || !sorted_token_rows || !out_tile_expert_ids || !out_tile_offsets || !out_token_rows) {
        return 0u;
    }
    if (num_assignments == 0u || num_assignments > SPARK_VERIFY_MAX_EXPERT_ASSIGNMENTS || (m_tile != 8u && m_tile != 16u)) {
        return 0u;
    }
    out_tile_offsets[0] = 0u;
    while (idx < num_assignments) {
        uint32_t eid = sorted_expert_ids[idx];
        uint32_t run_end = idx + 1u;
        while (run_end < num_assignments && sorted_expert_ids[run_end] == eid && (run_end - idx) < m_tile) {
            run_end++;
        }
        if (tiles >= max_tiles) {
            return 0u;
        }
        for (uint32_t j = idx; j < run_end; ++j) {
            out_token_rows[j] = sorted_token_rows[j];
        }
        out_tile_expert_ids[tiles] = eid;
        tiles++;
        out_tile_offsets[tiles] = run_end;
        idx = run_end;
    }
    return tiles;
}

static inline int SparkVerifyDispatchMoeRowInvariant(
    uint32_t commit,
    uint32_t sequences,
    uint32_t m_rows,
    uint32_t n_dim,
    uint32_t k_dim,
    const uint32_t *sorted_expert_ids,
    const uint32_t *sorted_token_rows,
    uint32_t num_assignments,
    const uint16_t *expert_weights_bf16,
    const uint16_t *act_bf16,
    uint16_t *out_bf16,
    uint32_t *dev_expert_ids,
    uint32_t *dev_tile_offsets,
    uint32_t *dev_token_rows,
    float *partial_f32,
    size_t partial_cap_floats,
    uint32_t *split_locks,
    size_t lock_cap_words,
    SparkVerifyMoeLaunchFn launch_fn,
    void *stream_ctx
) {
    SparkVerifyLaunchDims dims;
    SparkVerifyMoeKernelId kid;
    uint32_t m_tile;
    uint32_t k_splits;
    uint32_t num_tiles;
    size_t blocks;
    if (!SparkVerifyIsRowInvariant(commit, sequences, m_rows) || !launch_fn) {
        return -1;
    }
    if (n_dim == 0u || (k_dim & 31u) != 0u || !expert_weights_bf16 || !act_bf16 || !out_bf16) {
        return -1;
    }
    k_splits = SparkVerifySelectKSplits(n_dim);
    if (k_dim < (k_splits * 32u)) {
        return -1;
    }
    m_tile = SparkVerifySelectMTile(m_rows);
    num_tiles = SparkVerifyPackMoeTiles(
        sorted_expert_ids, sorted_token_rows, num_assignments, m_tile,
        dev_expert_ids, dev_tile_offsets, dev_token_rows, SPARK_VERIFY_MAX_MOE_TILES
    );
    if (num_tiles == 0u) {
        return -1;
    }
    dims.grid_x = (n_dim + 63u) >> 6;
    dims.grid_y = num_tiles;
    dims.grid_z = k_splits;
    dims.block_x = 128u;
    dims.m_tile = m_tile;
    dims.k_splits = k_splits;
    blocks = (size_t)dims.grid_x * (size_t)num_tiles;
    dims.partial_floats = blocks * (size_t)k_splits * 1024u;
    dims.lock_words = blocks;
    if (!partial_f32 || !split_locks || partial_cap_floats < dims.partial_floats || lock_cap_words < dims.lock_words) {
        return -2;
    }
    if (m_tile == 8u) {
        kid = (k_splits == 8u) ? SPARK_VERIFY_MOE_M8_KS8_BF16 : SPARK_VERIFY_MOE_M8_KS4_BF16;
    } else {
        kid = (k_splits == 8u) ? SPARK_VERIFY_MOE_M16_KS8_BF16 : SPARK_VERIFY_MOE_M16_KS4_BF16;
    }
    return launch_fn(
        kid, &dims, expert_weights_bf16, act_bf16,
        dev_expert_ids, dev_tile_offsets, dev_token_rows,
        out_bf16, partial_f32, split_locks, num_tiles, n_dim, k_dim, stream_ctx
    );
}

static inline uint32_t SparkVerifyFilterDraftTreeBranches(
    const SparkVerifyDraftNode *in_nodes,
    uint32_t in_count,
    float trunk_min_conf,
    float branch_min_conf,
    uint32_t max_verify_rows,
    SparkVerifyDraftNode *out_nodes
) {
    int32_t slot_remap[SPARK_VERIFY_MAX_ROWS];
    uint32_t kept = 0u;
    uint32_t cap = (max_verify_rows > SPARK_VERIFY_MAX_ROWS) ? SPARK_VERIFY_MAX_ROWS : max_verify_rows;
    float t_floor = (trunk_min_conf > 0.0f) ? trunk_min_conf : SPARK_VERIFY_TRUNK_MIN_CONFIDENCE;
    float b_floor = (branch_min_conf >= SPARK_VERIFY_BRANCH_MIN_CONFIDENCE)
        ? branch_min_conf
        : SPARK_VERIFY_BRANCH_MIN_CONFIDENCE;
    if (!in_nodes || !out_nodes || in_count == 0u || cap == 0u) {
        return 0u;
    }
    for (uint32_t i = 0u; i < SPARK_VERIFY_MAX_ROWS; ++i) {
        slot_remap[i] = -2;
    }
    for (uint32_t i = 0u; i < in_count && i < SPARK_VERIFY_MAX_ROWS; ++i) {
        SparkVerifyDraftNode cur = in_nodes[i];
        float req = cur.is_secondary_branch ? b_floor : t_floor;
        int32_t mapped_parent = -1;
        if (kept >= cap || cur.token_id < 0 || cur.confidence < req) {
            continue;
        }
        if (cur.parent_slot >= 0) {
            if ((uint32_t)cur.parent_slot >= i || slot_remap[cur.parent_slot] < 0) {
                continue;
            }
            mapped_parent = slot_remap[cur.parent_slot];
        }
        cur.parent_slot = mapped_parent;
        slot_remap[i] = (int32_t)kept;
        out_nodes[kept] = cur;
        kept++;
    }
    return kept;
}

#endif
