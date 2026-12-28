#!/usr/bin/env python3
import argparse
import sys
import unicodedata

HANGUL_FIRST = 0xAC00
HANGUL_LAST = 0xD7A3


def codepoints():
    for value in range(0x110000):
        if 0xD800 <= value <= 0xDFFF:
            continue
        yield value


def tables():
    combining = []
    decompositions = []
    compositions = []
    for value in codepoints():
        character = chr(value)
        klass = unicodedata.combining(character)
        if klass:
            combining.append((value, klass))
        if HANGUL_FIRST <= value <= HANGUL_LAST:
            continue
        decomposed = unicodedata.normalize("NFD", character)
        if decomposed != character:
            decompositions.append((value, [ord(item) for item in decomposed]))
        mapping = unicodedata.decomposition(character)
        if mapping and not mapping.startswith("<"):
            parts = [int(item, 16) for item in mapping.split()]
            if len(parts) == 2 and unicodedata.normalize("NFC", character) == character:
                compositions.append((parts[0], parts[1], value))
    compositions.sort()
    return combining, decompositions, compositions


def rows(items, width):
    return ["    " + ",".join(items[start:start + width]) + "," for start in range(0, len(items), width)]


def pack_u32_pairs(u32_list):
    out = []
    for i in range(0, len(u32_list), 2):
        lo = u32_list[i]
        hi = u32_list[i + 1] if i + 1 < len(u32_list) else 0
        out.append(f"0x{((hi << 32) | lo):016X}ull")
    return out


def render(combining, decompositions, compositions, version=None, per_byte=None):
    pool = []
    index_packed = []
    longest = 0
    for value, sequence in decompositions:
        n = len(sequence)
        if n > longest:
            longest = n
        if n <= 2:
            cp0 = sequence[0]
            cp1 = sequence[1] if n == 2 else 0
            index_packed.append((value << 43) | (cp1 << 21) | cp0)
        else:
            off = len(pool)
            pool.extend(sequence)
            index_packed.append((value << 43) | (1 << 42) | (n << 21) | off)
    if version is None:
        version = unicodedata.unidata_version
    if per_byte is None:
        per_byte = max(-(-len(unicodedata.normalize("NFD", chr(value))) // len(chr(value).encode("utf-8"))) for value in codepoints())
    comb_u32 = [(value << 8) | klass for value, klass in combining]
    lines = ["#pragma once", "", "#include <stdint.h>", ""]
    lines.append(f'#define SPARK_UNICODE_NFC_VERSION "{version}"')
    lines.append(f"#define SPARK_UNICODE_NFC_MAX_DECOMPOSITION {max(longest, 3)}u")
    lines.append("#define SPARK_UNICODE_NFC_UTF8_MAX_BYTES 4u")
    lines.append(f"#define SPARK_UNICODE_NFC_MAX_CODEPOINTS_PER_BYTE {per_byte}u")
    lines.append(f"#define SPARK_UNICODE_NFC_COMBINING_COUNT {len(combining)}u")
    lines.append(f"#define SPARK_UNICODE_NFC_DECOMPOSITION_COUNT {len(index_packed)}u")
    lines.append(f"#define SPARK_UNICODE_NFC_COMPOSITION_COUNT {len(compositions)}u")
    lines.append("")
    lines.append("static const uint64_t g_spark_unicode_nfc_combining[] =\n{")
    lines += rows(pack_u32_pairs(comb_u32), 5)
    lines.append("};\n")
    lines.append("static const uint64_t g_spark_unicode_nfc_decomposition_index[] =\n{")
    lines += rows([f"0x{entry:016X}ull" for entry in index_packed], 5)
    lines.append("};\n")
    lines.append("static const uint64_t g_spark_unicode_nfc_decomposition_pool[] =\n{")
    lines += rows(pack_u32_pairs(pool), 5)
    lines.append("};\n")
    lines.append("static const uint64_t g_spark_unicode_nfc_composition[] =\n{")
    lines += rows([f"0x{((first << 42) | (second << 21) | value):016X}ull" for first, second, value in compositions], 5)
    lines.append("};")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    parser.add_argument("--check", action="store_true")
    arguments = parser.parse_args()
    text = render(*tables())
    if arguments.check:
        with open(arguments.output) as handle:
            current = handle.read()
        if current != text:
            print(f"{arguments.output} differs from Unicode {unicodedata.unidata_version} tables", file=sys.stderr)
            return 1
        return 0
    with open(arguments.output, "w") as handle:
        handle.write(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
