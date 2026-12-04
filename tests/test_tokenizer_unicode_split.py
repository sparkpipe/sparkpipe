#!/usr/bin/env python3
import json
import re
import subprocess
import sys
import tempfile
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TOOL = ROOT / "build/sparkpipe_split"
TABLES = ROOT / "text/unicode_class_tables.h"
CASE_TABLES = ROOT / "text/unicode_case_tables.h"
FIXTURE = ROOT / "tests/fixtures/tokenizer_unicode_split_hf.json"
GLM_TOKENIZER = ROOT / "qualification/ds4_eval/tokenizer/glm-5.3-flash-tokenizer.json"


def run_records(tokenizer_path, texts, *extra):
    payload = b"\0".join(text.encode("utf-8") for text in texts)
    result = subprocess.run([str(TOOL), str(tokenizer_path), *extra], input=payload, capture_output=True)
    if result.returncode != 0:
        raise AssertionError(result.stderr.decode(errors="replace"))
    lines = result.stdout.decode().split("\n")[:-1]
    if len(lines) != len(texts):
        raise AssertionError(f"{len(lines)} result lines for {len(texts)} records")
    return [line if line.startswith("error") else [int(item) for item in line.split()] for line in lines]


def table_ranges(path=TABLES):
    return [[int(first, 16), int(last, 16), int(klass)] for first, last, klass in
            re.findall(r"\{0x([0-9A-F]+)u,0x([0-9A-F]+)u,(\d)u\}", path.read_text())]


def main():
    failures = []
    built = subprocess.run(["make", "-s", "build/sparkpipe_split"], cwd=ROOT, capture_output=True, text=True)
    if built.returncode != 0:
        print(built.stdout + built.stderr)
        return 1
    fixture = json.loads(FIXTURE.read_text())
    texts = fixture["texts"]
    version = re.search(r'SPARK_UNICODE_CLASS_VERSION "([0-9.]+)"', TABLES.read_text()).group(1)
    if version == unicodedata.unidata_version:
        check = subprocess.run([sys.executable, str(ROOT / "tools/gen_unicode_class_tables.py"), "--output", str(TABLES), "--case-output", str(CASE_TABLES), "--check"],
                               capture_output=True, text=True)
        if check.returncode != 0:
            failures.append(check.stderr.strip())
    if table_ranges() != fixture["oniguruma_class_ranges"]:
        failures.append("text/unicode_class_tables.h differs from the Oniguruma classes recorded from HF tokenizers")
    if table_ranges(CASE_TABLES) != fixture["oniguruma_case_ranges"]:
        failures.append("text/unicode_case_tables.h differs from the Oniguruma letter cases recorded from HF tokenizers")
    compared = 0
    with tempfile.TemporaryDirectory() as directory:
        for name, entry in fixture["patterns"].items():
            path = Path(directory) / f"{name}.json"
            path.write_text(json.dumps(entry["tokenizer"]))
            ours = run_records(path, texts)
            for text, expected, got in zip(texts, entry["piece_ends"], ours):
                compared += 1
                if expected != got:
                    failures.append(f"{name}: {text!r}: HF piece ends {expected}, ours {got}")
        strip_path = Path(directory) / "added_strip.json"
        strip_path.write_text(json.dumps(fixture["added_strip"]["tokenizer"]))
        for text, expected, got in zip(texts, fixture["added_strip"]["ids"], run_records(strip_path, texts, "--encode")):
            if expected != got:
                failures.append(f"added_strip ids: {text!r}: HF {expected}, ours {got}")
        for flag in ("rstrip", "single_word"):
            refused = json.loads(json.dumps(fixture["added_strip"]["tokenizer"]))
            refused["added_tokens"][0][flag] = True
            refused_path = Path(directory) / f"refused_{flag}.json"
            refused_path.write_text(json.dumps(refused))
            loaded = subprocess.run([str(TOOL), str(refused_path)], input=b"a", capture_output=True)
            if loaded.returncode == 0 or b"rstrip or single_word" not in loaded.stderr:
                failures.append(f"an added token with {flag} loaded without a refusal: rc={loaded.returncode} {loaded.stderr[-200:]!r}")
        broken = Path(directory) / "letters.json"
        payload = subprocess.run([str(TOOL), str(broken)], input=b"ok \xff", capture_output=True)
        if not payload.stdout.decode().startswith("error"):
            failures.append(f"invalid UTF-8 split without an error: {payload.stdout!r}")
        raon_cases = [
            ("Hello world! How are you?", ["Hello world", "!", " How are you", "?"]),
            ("don't I'll we've it's", ["don", "'", "t I", "'", "ll we", "'", "ve it", "'", "s"]),
            ("안녕하세요 한국어 테스트!", ["안녕하세요 한국어 테스트", "!"]),
            ("你好世界 a b一二 c d", ["你好世界", " a b", "一二", " c d"]),
            ("東京タワーへ行く カタカナ・ひらがな!", ["東京タワーへ行く", " カタカナ・ひらがな", "!"]),
            ("1 12 123 1234 12345 123456 1234567 12345678 123456789",
             ["1", " ", "12", " ", "123", " ", "1", "234", " ", "12", "345", " ", "123", "456",
              " ", "1", "234", "567", " ", "12", "345", "678", " ", "123", "456", "789"]),
            ("١٢٣٤٥٦٧ １２３４", ["١", "٢٣٤", "٥٦٧", " ", "１", "２３４"]),
            ("a  b  \n\n  x", ["a", " ", " b", "  \n\n", " ", " x"]),
            ("!!!///\r\n?!\n/", ["!!!///\r\n", "?!\n/"]),
            ("🚀🔥 Hello 🌍! 12345 ✨", ["🚀🔥", " Hello", " 🌍!", " ", "12", "345", " ✨"]),
        ]
        raon_path = Path(directory) / "ideograph_phrase.json"
        raon_texts = [t for t, _ in raon_cases]
        for (text, expected_pieces), got_ends in zip(raon_cases, run_records(raon_path, raon_texts)):
            raw = text.encode("utf-8")
            got_pieces = [raw[a:b].decode("utf-8") for a, b in zip([0] + got_ends[:-1], got_ends)]
            if got_pieces != expected_pieces:
                failures.append(f"ideograph_phrase case {text!r}: expected {expected_pieces!r}, got {got_pieces!r}")
        for bad_bytes in (b"ok \xff", b"1234\xff", b"\xe4\xb8\x80\xff"):
            bad_res = subprocess.run([str(TOOL), str(raon_path)], input=bad_bytes, capture_output=True)
            if not bad_res.stdout.decode().startswith("error"):
                failures.append(f"ideograph_phrase invalid UTF-8 {bad_bytes!r} split without error: {bad_res.stdout!r}")
    glm = run_records(GLM_TOKENIZER, texts, "--encode")
    for text, expected, got in zip(texts, fixture["glm_ids"], glm):
        if expected != got:
            failures.append(f"glm-5.3-flash ids: {text!r}: HF {expected}, ours {got}")
    if failures:
        for failure in failures[:40]:
            print("FAIL", failure)
        print(f"{len(failures)} failures")
        return 1
    print(f"PASS pre-tokenizer splits match HF tokenizers {fixture['tokenizers_version']}: {len(fixture['patterns'])} patterns x {len(texts)} texts ({compared} splits), "
          f"{len(fixture['oniguruma_class_ranges'])} Oniguruma class ranges, {len(fixture['oniguruma_case_ranges'])} letter case ranges, {len(texts)} glm-5.3-flash encodings, {len(texts)} lstrip added-token encodings")
    return 0


if __name__ == "__main__":
    sys.exit(main())
