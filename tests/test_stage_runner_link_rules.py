#!/usr/bin/env python3
"""Host check that every production GPU adapter and drafter links the NVRM device library with pure C."""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HEAD = re.compile(r'^([^\t#=][^=]*?):(?!=)')
DEFINITION = re.compile(r'^(?:[^\t#\n=]*?:[ \t]*)?([A-Za-z0-9_]+)\s*(?::|\+|\?)?=[ \t]*((?:.*\\\n)*.*)$', re.M)


def rules(makefile):
    found, current = [], None
    for line in makefile.split('\n'):
        if line.startswith('\t'):
            if current is not None:
                current[1].append(line)
            continue
        match = HEAD.match(line)
        if match is None or re.match(r'^[A-Za-z0-9_]+\s*[:?+]?=', line) or line.split()[0] in ('define', 'endef', 'ifeq', 'ifneq', 'else', 'endif'):
            current = None if line.strip() else current
            continue
        current = (match.group(1).strip(), [], line[match.end():])
        found.append(current)
    return found


def expanded(makefile, recipe):
    text = ' '.join(recipe)
    pending = dict(re.findall(r'^define (\S+)\n(.*?)\nendef', makefile, re.M | re.S))
    changed = True
    while changed:
        changed = False
        for name in list(pending):
            if '$(call ' + name + ',' in text or '$(' + name + ')' in text:
                text += ' ' + pending.pop(name)
                changed = True
    return text


def definitions(makefile, variable):
    values = []
    for match in re.finditer(r'^' + re.escape(variable) + r'\s*(?::|\+|\?)?=[ \t]*((?:.*\\\n)*.*)$', makefile, re.M):
        values += match.group(1).replace('\\\n', ' ').split()
    return values


def listed(makefile, variable):
    found, pending = set(), definitions(makefile, variable)
    while pending:
        token = pending.pop()
        if token in found:
            continue
        found.add(token)
        reference = re.fullmatch(r'\$\(([A-Za-z0-9_]+)\)', token)
        if reference is not None:
            pending += definitions(makefile, reference.group(1))
    return found


def reaching(makefile, root):
    names, changed = {root}, True
    while changed:
        changed = False
        for match in DEFINITION.finditer(makefile):
            name, value = match.group(1), match.group(2)
            if name not in names and any('$(' + known + ')' in value for known in names):
                names.add(name)
                changed = True
    return names


def targets(head):
    found, depth, current = [], 0, ''
    for character in head:
        if character == '(':
            depth += 1
        elif character == ')':
            depth -= 1
        if character.isspace() and depth == 0:
            if current:
                found.append(current)
            current = ''
            continue
        current += character
    if current:
        found.append(current)
    return found


def main():
    failures = []
    makefile = (ROOT / 'Makefile').read_text()
    stage_runner = listed(makefile, 'STAGE_RUNNER_BINARIES')
    drafters = listed(makefile, 'DRAFTER_MODULES')
    nvrm_adapters = listed(makefile, 'NVRM_SERVING_ADAPTERS')
    if not stage_runner:
        failures.append('the Makefile defines no STAGE_RUNNER_BINARIES')
    if '$(STAGE_RUNNER_BINARIES): $(DEVICE_NVRM_LIBRARY)' not in makefile:
        failures.append('STAGE_RUNNER_BINARIES no longer depend on the NVRM device library')
    if 'libsparkpipe_device_cuda' in makefile:
        failures.append('Makefile still references deleted libsparkpipe_device_cuda')
    if 'NVRM_TWIN' in makefile:
        failures.append('Makefile still defines obsolete NVRM_TWIN')
    linking = reaching(makefile, 'RUNTIME_LIBRARY')
    if 'ADAPTER_LIBRARIES' not in linking:
        failures.append('$(ADAPTER_LIBRARIES) no longer reaches $(RUNTIME_LIBRARY)')
    checked_pure_c = 0
    for head, recipe, prerequisites in rules(makefile):
        text = expanded(makefile, recipe)
        links_runtime = any('$(' + name + ')' in text for name in linking)
        for target in targets(head):
            is_drafter = target in drafters
            is_adapter = target in nvrm_adapters
            if is_drafter or is_adapter:
                checked_pure_c += 1
                if '$(NVCC)' in text:
                    failures.append(f'{target} must build with $(CC), not $(NVCC)')
                if '-lcudart' in text or '-lcuda' in text:
                    failures.append(f'{target} must not link -lcudart or -lcuda')
                if '$(DEVICE_NVRM_LIBRARY)' not in prerequisites and target not in stage_runner:
                    failures.append(f'{target} does not depend on $(DEVICE_NVRM_LIBRARY)')
            if target.endswith('_verify_frames') or target.endswith('_verify_frames_bf16'):
                if '-lsparkpipe_device_nvrm' not in text and '$(NVRM_DEVICE_LINK)' not in text:
                    failures.append(f'{target} pulls weightd in from the runtime library but does not link libsparkpipe_device_nvrm')
    if checked_pure_c == 0:
        failures.append('the rule parser found zero pure-C adapters or drafters')
    gate = (ROOT / 'tools' / 'cuda13_sm121a_compile_gate.sh').read_text()
    if 'make_variable STAGE_RUNNER_BINARIES' not in gate or '"${stage_runner_binaries[@]}"' not in gate:
        failures.append('the sm_121a compile gate does not build STAGE_RUNNER_BINARIES')
    for failure in failures:
        print('FAIL ' + failure)
    if not failures:
        print(f'PASS stage-runner link rules: {checked_pure_c} pure-C NVRM adapters and drafters link libsparkpipe_device_nvrm with zero nvcc/-lcudart/-lcuda')
    return 1 if failures else 0


if __name__ == '__main__':
    sys.exit(main())
