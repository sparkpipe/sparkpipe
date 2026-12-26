# Text Tokenizer & Unicode Boundary External Guarantees (`BH_V_EXT`)

Demand-side tokenization, Unicode NFC normalization, Base64 vocabulary decode, and EOS/special-token contracts guaranteed to `model-families/`, `inference/`, and `runtime/`:

- **EXT-TEXT-001 (`tok_emit_token`, `tok_find_special_at`)**: Token emission never writes past `token_capacity`, counting excess tokens strictly in `overflow_token_count`, and special/EOS token matching honors `match_special` fail-closed (`E49`).
- **EXT-TEXT-002 (`tok_b64_val`, `tok_b64_decode`)**: Compiled vocabulary Base64 decoding rejects non-multiple-of-4 frames, invalid alphabet bytes, empty payloads, and capacity overflows deterministically (`E49`).
- **EXT-TEXT-003 (`tok_nfc_decompose`, `tok_match_contraction`)**: Hangul syllable NFC decomposition (`U+AC00..U+D7A3`) and ASCII contraction splitting respect exact byte/codepoint boundaries without out-of-bounds reads (`E49`).
- **EXT-TEXT-004 (`SparkTokenizerSidecarReset`)**: Sidecar initialization pins ABI version and descriptor size invariants deterministically (`E49`).
