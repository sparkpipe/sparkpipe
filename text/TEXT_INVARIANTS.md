# Text Subsystem Invariant Ledger (`BH_V_INV`)

- **TEXT-01 (`E49`)**: Token buffer capacity bound and `token_count + overflow_token_count` conservation (`tok_emit_token`).
- **TEXT-02 (`E49`)**: Fail-closed Base64 alphabet and 4-byte block validation (`tok_b64_val`, `tok_b64_decode`).
- **TEXT-03 (`E49`)**: Exact Hangul NFC syllable decomposition bijection and contraction boundary safety (`tok_nfc_decompose`, `tok_match_contraction`).
