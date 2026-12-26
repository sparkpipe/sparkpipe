# SparkPipe Text Tokenizer, Unicode NFC & EOS Contract Subsystem (`BH_V_SPEC`)

Provides zero-dependency BPE/Metaspace tokenization, HuggingFace JSON and compiled binary sidecar loading, Unicode NFC Hangul/combining normalization, and pre-tokenization split state machines.

- **Invariants**: `text/FAMILY_E_INVARIANTS.md` (`E49`) and `text/TEXT_INVARIANTS.md`.
- **Mechanized Proofs**: `text/proofs/SparkTextTokenizerE49.lean` (Lean 4), `text/proofs/SparkTextTokenizerE49.v` (Rocq 9), and `text/proofs/proof_sparkpipe_text.c`.
- **Earned Unit Harness**: `text/tests/unit/test_sparkpipe_text_unit.c` (`>= 80%` `B2` differential mutant detection).
