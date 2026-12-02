#!/usr/bin/env python3
import json
import pathlib
import re
import shlex
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
STAGE_SOURCE = ROOT / "modules" / "glm53_flash_tp16_resident_decode_stage" / "source" / "spark_glm53_flash_tp16_stage_model.c"


def main():
    failures = []
    text = STAGE_SOURCE.read_text()
    match = re.search(
        r'"sparkpipe_glm53_flash"\s*,\s*"([^"]+)"\s*,\s*"([0-9a-f]{40})"',
        text,
    )
    if not match:
        print(f"FAIL {STAGE_SOURCE.name} no longer spells sparkpipe_glm53_flash model and revision strings; update this test with it")
        return 1
    model_name, revision_sha = match.group(1), match.group(2)
    swap = {entry["id"]: entry for entry in json.loads((ROOT / "deployment" / "hub" / "model_swap.json").read_text())["models"]}
    warm = swap["glm-5.3-flash"].get("node_warm", "")
    words = shlex.split(re.sub(r"\$\([^)]*\)", "SUBSTITUTION", warm.split("&&")[-1].split(">", 1)[0]))
    if not words or not words[0].endswith("weightd_warm"):
        failures.append(f"the glm-5.3-flash swap entry has no weightd_warm command: {warm!r}")
    else:
        positional = [word for word in words[1:] if not word.startswith("--")]
        if len(positional) < 5 or positional[3] != revision_sha:
            failures.append(f"the glm-5.3-flash warm passes revision {positional[3] if len(positional) > 3 else None!r}, but the stage registers its expert "
                            f"arena with weightd as {model_name} revision {revision_sha!r} ({STAGE_SOURCE.name}); a shared warm with another revision "
                            f"finds no arena and the swap fails")
        if "--model" in words or "--family" in words:
            failures.append("the glm-5.3-flash warm must take weightd_warm's default module tag, which is the stage's glm5_next_stage")
        if model_name != "glm5_next_stage":
            failures.append(f"the stage registers as {model_name}, not weightd_warm's default glm5_next_stage; the warm needs --model")
    for failure in failures:
        print("FAIL", failure)
    if failures:
        return 1
    print(f"PASS glm-5.3-flash warm identity: the swap controller's warm asks weightd for the {model_name} arena under the revision the stage registers ({revision_sha[:8]})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
