# Family E — Text Tokenizer, Unicode & EOS Invariants (E49)

Authoritative Family `E` invariant bindings for `text/` across `BH_V_EXT`, `BH_V_SPEC`, `BH_V_INV`, `BH_V_PROOF`, `BH_V_TEST`, and `BH_V_CODE`.

- **E49.** Bounded tokenizer emission, strict compiled-vocab decoding, and deterministic Unicode/EOS boundary parsing — Token emission preserves `token_count <= token_capacity` with exact overflow accounting, compiled Base64 decoding fails closed on malformed lengths/bytes or capacity overflow, Hangul NFC decomposition is bijective on `[0xAC00, 0xD7A3]`, and special/EOS token matching and sidecar descriptor resets enforce exact byte boundaries. [proved | spec | code: tok_emit_token, tok_b64_decode, tok_nfc_decompose, tok_match_contraction, SparkTokenizerSidecarReset]
