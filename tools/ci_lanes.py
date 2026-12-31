#!/usr/bin/env python3
import fnmatch
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

SITE_PATHS = (
    "site/*",
    "tools/sparkpipe_pay.py",
    "tools/sparkpipe_market.py",
    "tools/site_terms.py",
    "tools/site_kr_networks.py",
    "tools/site_models.py",
    "tools/rais_score.py",
    "tools/brand_logo.py",
    "tests/test_site.py",
    "tests/test_rais_score.py",
    "tests/test_site_app_audit.py",
    "tests/test_site_legal_audit.py",
    "tests/test_site_marketing_audit.py",
    "tests/test_chat_controls.py",
    "tests/test_pay.py",
    "tests/test_market.py",
    "tests/test_gateway_holder_cap.py",
    "tests/test_idle_fleet_gateway.py",
    "tests/test_sparkpipe_mcp_sp01.py",
    "tests/test_pinned_fleet_router.py",
    "deployment/vps/hyor.io/*",
    "deployment/vps/hyor-io.conf",
    "deployment/vps/sparkpipe-ai.conf",
    "deployment/vps/sparkpipe-ai-ssl.conf",
    "deployment/vps/sparkpipe-chat-local.conf",
    "deployment/vps/sparkpipe-lang.conf",
    "deployment/vps/sparkpipe-pay.conf",
    "deployment/vps/sparkpipe-pay.env.example",
    "deployment/vps/sparkpipe-pay.service",
    "deployment/vps/sparkpipe-pay-sandbox.service",
    "deployment/vps/sparkpipe-pay-sandbox.env.example",
    "deployment/vps/rspamd-dkim_signing.conf",
    "deployment/vps/rspamd-actions.conf",
    "deployment/vps/rspamd-redis.conf",
    "deployment/vps/postfix-main.cf",
    "deployment/vps/postfix-master.cf",
    "deployment/vps/dovecot-10-auth.conf",
    "deployment/vps/dovecot-99-sparkpipe.conf",
    "deployment/vps/certbot-reload-mail-services.sh",
    "docs/PAYMENTS.md",
    "docs/HOUR_MARKET.md",
    "docs/LITELLM_FRONTEND.md",
    "docs/brand/*",
)

LIGHT_PATHS = (
    "LICENSE",
    "LICENSE-*",
    "NOTICE",
    ".gitignore",
    ".gitattributes",
    ".mailmap",
    ".updaterepo-policy",
    ".github/pull_request_template.md",
    ".github/ISSUE_TEMPLATE/*",
    ".github/CODEOWNERS",
    "tools/ci_lanes.py",
    "tests/test_ci_lanes.py",
    "tests/test_tool_mediator_pillars.py",
    "tests/test_shadow_manager_tp4_t13.py",
    "tests/test_invariant_link_audit.py",
)

ENGINE_PATHS = (
    "Makefile",
    "*.mk",
    ".github/workflows/*",
    "cache/*",
    "config/*",
    "deployment/*",
    "examples/*",
    "experiments/*",
    "include/*",
    "inference/*",
    "model-families/*",
    "model_contracts/*",
    "modules/*",
    "node/*",
    "qualification/*",
    "ring/*",
    "runtime/*",
    "scheduler/*",
    "schema/*",
    "scripts/*",
    "skl2/*",
    "src/*",
    "proofs/*",
    "*/proofs/*",
    "tests/*",
    "text/*",
    "tools/*",
    "validation/*",
)

FAST_TESTS = (
    "tests/test_zero_cuda_deployment_gate.py",
    "tests/test_ci_lanes.py",
    "tests/test_code_size.py",
    "tests/test_ctoken_limits.py",
    "tests/test_simplicity.py",
    "tests/test_name_clarity.py",
    "tests/test_clone_dry.py",
    "tests/test_funcshape_dry_eval.py",
    "tests/test_neon_git_mediator_mcp.py",
    "tests/test_layering.py",
    "tests/test_c_safety_style.py",
    "tests/test_complexity_ceiling.py",
    "tests/test_memory_contracts.py",
    "tests/test_no_build_defaults.py",
    "tests/test_no_python_in_production.py",
    "tests/test_no_source_comments.py",
    "tests/test_no_weight_links.py",
    "tests/test_python_syntax.py",
    "tests/test_third_party_notices.py",
    "tests/test_dry_law.py",
    "tests/test_device_neutral.py",
    "tests/test_launch_path.py",
    "tests/test_gpu_api.py",
    "tests/test_no_symlinks.py",
    "tests/test_unlinked_components.py",
    "tests/test_sources_exist.py",
    "tests/test_package_manifest.py",
    "tests/test_name_lengths.py",
    "tests/test_upload_ordering_sites.py",
    "tests/test_ds4_spark_brickproof.py",
    "tests/test_node_baseline_audit.py",
    "tests/test_audit1_sp02_03_05_07.py",
    "tests/test_run_1h_thermal_soak.py",
)

MARKDOWN = re.compile(r"""["'/]docs["'/]|[A-Za-z0-9_./-]+\.md\b|\bREADME\b|\bTECHDEBT\b""")


def matches(path, patterns):
    return any(fnmatch.fnmatchcase(path, pattern) for pattern in patterns)


def site_path(path):
    return matches(path, SITE_PATHS)


def lane(path):
    if site_path(path):
        return "site"
    if matches(path, LIGHT_PATHS):
        return "repo"
    if path.endswith(".md") or path.startswith("docs/"):
        return "markdown"
    if matches(path, ENGINE_PATHS):
        return "engine"
    return "unclassified"


def markdown_path(path):
    return lane(path) == "markdown"


def engine_needed(paths):
    return paths is None or any(lane(path) in ("engine", "unclassified") for path in paths)


def tests_in(directory):
    return sorted(path for path in (ROOT / directory).iterdir() if path.is_file() and path.suffix in (".py", ".sh"))


def uses(text, module):
    return re.search(rf"\b(?:import|from)\s+{re.escape(module)}\b|\b{re.escape(module)}\.py\b", text)


def markdown_tests():
    tools = {path.stem: path.read_text(encoding="utf-8", errors="replace") for path in tests_in("tools")}
    readers = {name for name, text in tools.items() if MARKDOWN.search(text)}
    while True:
        more = {name for name, text in tools.items() if name not in readers and any(uses(text, module) for module in readers)}
        if not more:
            break
        readers |= more
    found = []
    for path in tests_in("tests"):
        text = path.read_text(encoding="utf-8", errors="replace")
        if MARKDOWN.search(text) or any(uses(text, module) for module in readers):
            found.append(path.relative_to(ROOT).as_posix())
    return found


def light_tests(paths):
    chosen = [path.relative_to(ROOT).as_posix() for path in tests_in("tests") if site_path(path.relative_to(ROOT).as_posix())]
    chosen += list(FAST_TESTS)
    if paths and any(markdown_path(path) for path in paths):
        chosen += markdown_tests()
    return list(dict.fromkeys(chosen))


def changed(base, head):
    if not base or set(base) == {"0"}:
        return None
    run = subprocess.run(["git", "diff", "--name-only", f"{base}...{head}"], capture_output=True, text=True)
    if run.returncode != 0:
        return None
    return [line for line in run.stdout.splitlines() if line]


def main(argv):
    if argv[1:] == ["full"]:
        paths = None
    elif len(argv) == 3:
        paths = changed(argv[1], argv[2])
    else:
        print("usage: ci_lanes.py BASE HEAD | full", file=sys.stderr)
        return 2
    for path in paths or []:
        print(f"{lane(path):12} {path}", file=sys.stderr)
    print(f"engine={'true' if engine_needed(paths) else 'false'}")
    print(f"build={'true' if paths and any(markdown_path(path) for path in paths) else 'false'}")
    print(f"tests={' '.join(light_tests(paths))}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
