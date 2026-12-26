# Collective Pack-Window, DFT3 Wire & Multi-Round Chunking Specification (`BH_V_SPEC`)

1. **Fixed-Order Collective & DFT3 Little-Endian Framing (`E36`)**: 32-bit wire fields serialize in little-endian byte order `b0 + 256*b1 + 65536*b2 + 16777216*b3`, and fabric topology validation rejects invalid rank indices or MTU bounds.
2. **Overflow-Closed Pack-Window & Deadline Sizing (`E37`)**: `dc = dense_buffers * ranks` and `ec = expert_slots + 2 * SPARK_PACK_WINDOW_STAGES`; any overflow in `dc * dense_capacity + ec * expert_capacity` returns `UINT64_MAX`.
3. **Logical-Batch Multi-Round Chunk Conservation (`E50`)**: Any batch `B >= 0` with round capacity `C > 0` partitions into rounds whose lengths sum exactly to `B`.
