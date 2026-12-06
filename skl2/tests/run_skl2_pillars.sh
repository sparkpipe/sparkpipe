#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/skl2_pillars.XXXXXX")"
trap 'rm -rf "$TMP_DIR"' EXIT
CC_BIN="${CC:-cc}"
CFLAGS="-std=c11 -Wall -Wextra -Werror -g -O1 -fsanitize=address,undefined -I$ROOT -I$ROOT/include -I$ROOT/skl2/compiler_c"
for src in \
    "$ROOT/skl2/compiler_c/skl2_lex.c" \
    "$ROOT/skl2/compiler_c/skl2_parse.c" \
    "$ROOT/skl2/compiler_c/skl2_lower.c" \
    "$ROOT/skl2/compiler_c/sklc_codegen.c" \
    "$ROOT/skl2/compiler_c/sklc_elf.c" \
    "$ROOT/skl2/compiler_c/sklc_isa_sm121.c" \
    "$ROOT/src/spark_sha256.c"; do
    obj="$TMP_DIR/$(basename "$src" .c).o"
    $CC_BIN $CFLAGS -c "$src" -o "$obj"
done
ar rcs "$TMP_DIR/libskl2_test.a" "$TMP_DIR"/*.o
for suite in \
    "$ROOT/skl2/tests/proofs/proof_skl2_frontend_and_lowering.c" \
    "$ROOT/skl2/tests/proofs/proof_skl2_isa_encoding.c" \
    "$ROOT/skl2/tests/proofs/proof_skl2_abi_and_containers.c" \
    "$ROOT/skl2/tests/proofs/proof_skl2_kernel_invariants.c" \
    "$ROOT/skl2/tests/unit/test_skl2_frontend_invariants.c" \
    "$ROOT/skl2/tests/unit/test_skl2_lowering_and_abi_invariants.c" \
    "$ROOT/skl2/tests/unit/test_skl2_kernel_invariants.c" \
    "$ROOT/skl2/tests/fuzz/fuzz_skl2_frontend.c" \
    "$ROOT/skl2/tests/fuzz/fuzz_skl2_kernel_contracts.c"; do
    bin="$TMP_DIR/$(basename "$suite" .c)"
    $CC_BIN $CFLAGS "$suite" "$TMP_DIR/libskl2_test.a" -lm -o "$bin"
    (cd "$ROOT" && "$bin")
done
