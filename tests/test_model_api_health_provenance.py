#!/usr/bin/env python3
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import rais_bench

HARNESS = r'''
#include <assert.h>
#define main SparkModelApiMain
#include "node/model_api.c"
#undef main
#include <arpa/inet.h>

int main(int argc, char **argv)
{
	struct sockaddr_in address;
	socklen_t length = sizeof(address);
	int server, handled = 0, limit = argc > 1 ? atoi(argv[1]) : 4;
	api_init_binary_sha256(argc > 0 ? argv[0] : 0);
	S.ready = 1;
	S.health_rank_count = 1u;
	S.health_connected_rank_count = 1u;
	S.health_missing_rank = UINT32_MAX;
	S.health_degraded_rank = UINT32_MAX;
	S.health_write_alert_rank = UINT32_MAX;
	S.last_activity_ms = api_now_ms();
	server = socket(AF_INET, SOCK_STREAM, 0);
	assert(server >= 0);
	memset(&address, 0, sizeof(address));
	address.sin_family = AF_INET;
	address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
	assert(bind(server, (struct sockaddr *)&address, sizeof(address)) == 0);
	assert(listen(server, SOMAXCONN) == 0);
	assert(getsockname(server, (struct sockaddr *)&address, &length) == 0);
	printf("%u\n", (unsigned)ntohs(address.sin_port));
	fflush(stdout);
	while (handled < limit)
	{
		int client = accept(server, 0, 0);
		if (client < 0)
			continue;
		api_connection((void *)(intptr_t)client);
		handled++;
	}
	close(server);
	return 0;
}
'''


def _run_probe_case(binary: Path, expected_sha: str, env_overrides: dict[str, str], exp_backend: str, exp_provider: str) -> None:
    env = dict(os.environ)
    for k in ("SPARKPIPE_DEVICE_BACKEND", "SPARKPIPE_DEVICE", "SPARKPIPE_KERNEL_PROVIDER"):
        env.pop(k, None)
    env.update(env_overrides)
    proc = subprocess.Popen(
        [str(binary), "3"],
        cwd=ROOT,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        assert proc.stdout is not None
        port_line = proc.stdout.readline().strip()
        assert port_line.isdigit(), f"unexpected port line: {port_line!r}"
        url = f"http://127.0.0.1:{int(port_line)}"

        with urllib.request.urlopen(f"{url}/health", timeout=5.0) as resp:
            assert resp.status == 200, resp.status
            health = json.loads(resp.read().decode("utf-8"))
        assert health["status"] == "ok", health
        assert health["commit"] == "a1b2c3d4e", health
        assert health["binary_sha256"] == expected_sha, health
        assert health["backend"] == exp_backend, health
        assert health["kernel_provider"] == exp_provider, health

        prov = rais_bench.probe_server_provenance(url, timeout=5.0)
        assert prov["source"] == "server", prov
        assert prov["commit"] == "a1b2c3d4e", prov
        assert prov["binary_sha256"] == expected_sha, prov
        assert prov["backend"] == exp_backend, prov
        assert prov["kernel_provider"] == exp_provider, prov
    finally:
        proc.wait(timeout=10)
        if proc.returncode != 0:
            err = proc.stderr.read() if proc.stderr else ""
            raise AssertionError(f"harness failed rc={proc.returncode}: {err}")


def main() -> None:
    makefile = (ROOT / "Makefile").read_text(encoding="utf-8")
    assert '-DSPARK_BUILD_COMMIT=\\"$(SPARK_BUILD_COMMIT)\\"' in makefile
    assert '-DSPARK_BUILD_BACKEND=\\"$(SPARKPIPE_DEVICE)\\"' in makefile
    assert '-DSPARK_BUILD_KERNEL_PROVIDER=\\"$(SPARK_BUILD_KERNEL_PROVIDER)\\"' in makefile

    with tempfile.TemporaryDirectory(prefix="api-health-prov-") as directory:
        source = Path(directory) / "probe.c"
        binary = Path(directory) / "probe"
        source.write_text(HARNESS, encoding="utf-8")
        subprocess.run(
            [
                "cc", "-std=c11", "-Wall", "-Wextra", "-Werror", "-O1", "-D_GNU_SOURCE", "-pthread",
                "-DSPARK_BUILD_COMMIT=\"a1b2c3d4e\"",
                "-DSPARK_BUILD_BACKEND=\"nvrm\"",
                "-DSPARK_BUILD_KERNEL_PROVIDER=\"skl2\"",
                "-I.", "-Iinclude", "-Isrc", "-Imodel-families/common/include",
                str(source),
                "build/libsparkpipe_runtime.a",
                "build/libsparkpipe_model_common.a",
                "build/libsparkpipe_core.a",
                "-ldl", "-lpthread", "-o", str(binary),
            ],
            cwd=ROOT,
            check=True,
        )
        expected_sha = hashlib.sha256(binary.read_bytes()).hexdigest()
        _run_probe_case(binary, expected_sha, {}, "nvrm", "skl2")
        _run_probe_case(
            binary,
            expected_sha,
            {"SPARKPIPE_DEVICE_BACKEND": "cuda", "SPARKPIPE_KERNEL_PROVIDER": "skl-overlay"},
            "cuda",
            "skl-overlay",
        )
        _run_probe_case(
            binary,
            expected_sha,
            {"SPARKPIPE_DEVICE": "nvrm", "SPARKPIPE_KERNEL_PROVIDER": "skl2\"test"},
            "nvrm",
            "skl2\"test",
        )
    print("PASS model_api /health exposes commit, binary_sha256, backend, and kernel_provider and rais_bench.probe_server_provenance parses source=server")


if __name__ == "__main__":
    main()
