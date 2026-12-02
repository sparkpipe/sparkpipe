#!/usr/bin/env bash
set -euo pipefail
repository_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
output_directory="${SPARK_CUDA_GATE_OUTPUT_DIRECTORY:-${repository_root}/build/cuda13_sm121a_gate}"
cuda_architecture="${CUDA_ARCH:-sm_121a}"
make_jobs="${SPARK_MAKE_JOBS:-$(nproc)}"
phase_wall="${SECONDS}"
gate_phase()
{
	echo "gate phase: $1: $(( SECONDS - phase_wall )) s wall"
	phase_wall="${SECONDS}"
}
"${repository_root}/tools/source_package_gate.sh"
if [[ "${cuda_architecture}" != "sm_121a" ]]; then
	echo "sm_121a gate requires CUDA_ARCH=sm_121a, got ${cuda_architecture}" >&2
	exit 2
fi
if [[ ! -f /usr/include/infiniband/verbs.h ]]; then
	echo "sm_121a gate requires libibverbs development headers" >&2
	exit 2
fi
python3 "${repository_root}/tools/glm52_model_contract.py" --check
gate_phase "source package and model contracts"
rm -rf "${output_directory}"
mkdir -p "${output_directory}/logs"
printf 'CUDA_ARCH=%s\nCOMPILER=skl2c\n' "${cuda_architecture}" > "${output_directory}/configuration.txt"

make -C "${repository_root}" -j"${make_jobs}" \
	build/skl2c build/sparkpipe_audit build/sparkpipe_cli build/sparkpipe_pack build/sparkpipe_telemetryd skl2-bundles \
	> "${output_directory}/logs/tools_and_bundles.txt" 2>&1
"${repository_root}/build/sparkpipe_audit" all > "${output_directory}/logs/purity_audit.txt" 2>&1
cat "${output_directory}/logs/purity_audit.txt"
for bundle in "${repository_root}"/build/bundles/*.skl2bin; do
	"${repository_root}/build/sparkpipe_cli" verify-bundle "${bundle}" >> "${output_directory}/logs/bundle_verify.txt"
done
gate_phase "skl2c, purity audit, and .skl2bin bundles"

make_variable()
{
	make -s --no-print-directory -C "${repository_root}" -f Makefile \
		-f <(printf 'print-%%:\n\t@echo $(%s)\n' '$*') "print-$1" \
		CUDA_ARCH="${cuda_architecture}"
}

adapters=()
while IFS= read -r variable; do
	adapters+=("$(make_variable "${variable}")")
done < <(sed -n 's/^\([A-Z0-9_]*_SERVING_ADAPTER\)[[:space:]]*:=.*/\1/p' "${repository_root}/Makefile" | grep -v '_METAL_SERVING_ADAPTER$')
if [[ "${#adapters[@]}" -eq 0 ]]; then
	echo "the Makefile names no serving adapters" >&2
	exit 5
fi
cuda_programs=(
	build/sparkpipe_model_residentd
	build/sparkpipe_weightd
	build/runtime_libs/libsparkpipe_device_nvrm.so
	"$(make_variable HIDDEN_TRANSPORT_SPARK_HOST_RDMA)"
)
if ! make -C "${repository_root}" -j"${make_jobs}" "${adapters[@]}" "${cuda_programs[@]}" \
	CUDA_ARCH="${cuda_architecture}" \
	> "${output_directory}/logs/adapters.txt" 2>&1; then
	tail -n 40 "${output_directory}/logs/adapters.txt" >&2
	echo "the serving adapters or NVRM programs do not build for sm_121a; see logs/adapters.txt" >&2
	exit 5
fi
gate_phase "serving adapters and NVRM programs"

read -r -a stage_runner_binaries <<<"$(make_variable STAGE_RUNNER_BINARIES)"
if ! make -C "${repository_root}" -j"${make_jobs}" "${stage_runner_binaries[@]}" \
	CUDA_ARCH="${cuda_architecture}" \
	> "${output_directory}/logs/stage_runner_binaries.txt" 2>&1; then
	grep -E 'undefined reference|(fatal )?error:|ld returned [1-9]' "${output_directory}/logs/stage_runner_binaries.txt" | head -n 20 >&2 || true
	echo "a stage-runner binary in STAGE_RUNNER_BINARIES does not build or link for sm_121a; see logs/stage_runner_binaries.txt" >&2
	exit 11
fi
gate_phase "stage-runner binaries and drafters"

printf '%s\n' "${adapters[@]}" > "${output_directory}/adapters.txt"
audited=()
for artifact in "${adapters[@]}" "${cuda_programs[@]}" "${stage_runner_binaries[@]}"; do
	if [[ ! -f "${repository_root}/${artifact}" ]]; then
		echo "build produced no ${artifact}" >&2
		exit 5
	fi
	if ldd "${repository_root}/${artifact}" | grep -E 'libcudart|libcuda|libstdc\+\+|not found'; then
		echo "forbidden CUDA/C++ or unresolved linkage in ${artifact}" >&2
		exit 6
	fi
	audited+=("${repository_root}/${artifact}")
done
gate_phase "ldd purity across adapters, NVRM programs, and drafters"

if command -v cuobjdump >/dev/null 2>&1; then
	if ! python3 -I "${repository_root}/skl2/tools/dependent_wait_audit.py" "${audited[@]}" > "${output_directory}/logs/dependent_wait_audit.txt" 2>&1; then
		grep -E '^(REFUSED|dependent)' "${output_directory}/logs/dependent_wait_audit.txt" >&2 || tail -n 20 "${output_directory}/logs/dependent_wait_audit.txt" >&2
		exit 9
	fi
	if ! python3 -I "${repository_root}/skl2/tools/kernel_spill_audit.py" "${audited[@]}" > "${output_directory}/logs/kernel_spill_audit.txt" 2>&1; then
		grep -E '^(REFUSED|kernel)' "${output_directory}/logs/kernel_spill_audit.txt" >&2 || tail -n 20 "${output_directory}/logs/kernel_spill_audit.txt" >&2
		exit 10
	fi
fi

(
	cd "${output_directory}"
	find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS
)
gate_phase "receipts"
echo "PASS pure-C11 sm_121a skl2 compile gate (${#adapters[@]} serving adapters, ${#stage_runner_binaries[@]} stage/drafter modules, zero CUDA/C++ linkage)"
