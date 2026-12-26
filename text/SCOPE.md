# Text Subsystem Operational & Verification Scope (`BH_V_EXT`)

- **In-Scope Modules**: `text/tokenizer.c`, `tokenizer_sidecar.c`, `tokenizer_bpe.h`, `tokenizer_compiled_io.h`, `tokenizer_nfc.h`, `tokenizer_split_regex.h`, `tokenizer_split_seq.h`, `tokenizer_vocab_parse.h`.
- **Formal & Sanitizer Plane**: Plane-C Lean 4 (`m5u4`) and Rocq 9 (`m5u5`) kernel verification + strict C11 ASan/UBSan (`0` jobs on `m5u0..m5u1`, `Fleet 5`, `Fleet 9`, or cold `omen5090`).
