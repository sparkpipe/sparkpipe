# Tokenizer Buffer Bounds, Base64 Frame & Unicode NFC Specification (`BH_V_SPEC`)

1. **Bounded Token Emission & Special/EOS Matching (`E49`)**: `tok_emit_token` writes `token_ids[token_count++]` iff `token_count < token_capacity` and increments `overflow_token_count` otherwise, conserving `token_count + overflow_token_count` by `+1` per emitted token.
2. **Strict Base64 Vocabulary Frame Validation (`E49`)**: `tok_b64_decode` enforces `src.bytes > 0`, `src.bytes % 4 == 0`, valid RFC 4648 alphabet characters, and `out_idx <= cap`.
3. **Hangul Syllable NFC Decomposition Bijection (`E49`)**: Every Hangul syllable `S in [0xAC00, 0xD7A3]` decomposes uniquely into `(L, V)` when `(S - 0xAC00) % 28 == 0` or `(L, V, T)` otherwise, with `S = 0xAC00 + (L - 0x1100)*588 + (V - 0x1161)*28 + T_off`.
