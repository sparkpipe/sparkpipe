#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
. "$SCRIPT_DIR/rollover_lib.sh"
REPO=${REPO:-$(cd "$SCRIPT_DIR/.." && pwd)}
SHA=$(cd "$REPO" && git rev-parse --short=9 "${1:-HEAD}")
HOST=${BUILD_HOST:-lenovo7}
OUT=${RELEASE_OUT:-/Users/mac/sparkpipe-coord/lanes/driver-sprint/fw-release-$SHA}
S=${RELEASE_WORK:-${TMPDIR:-/tmp}/sparkpipe-release}; mkdir -p "$S"
NVRM_RUNTIME="build/runtime_libs/libsparkpipe_device_nvrm.so build/runtime_libs/sparkpipe_device_kernels/tensor_map_build.cubin build/runtime_libs/sparkpipe_device_kernels/tensor_map_build.manifest build/runtime_libs/sparkpipe_device_kernels/program_ops.cubin build/runtime_libs/sparkpipe_device_kernels/program_ops.manifest"
NODE="build/sparkpipe_model_residentd build/weightd_warm build/libhidden_transport_spark_host_rdma_verbs.so build/sparkpipe_weightd build/weightd_receipt build/weightdctl build/sparkpipe_model_batch $NVRM_RUNTIME"
cd "$REPO"
COPYFILE_DISABLE=1 git archive --format=tar "$SHA" > "$S/src-$SHA.tar"
rm -rf "$S/tree-$SHA" && mkdir -p "$S/tree-$SHA" && tar -C "$S/tree-$SHA" -xf "$S/src-$SHA.tar"
SO=$(cd "$S/tree-$SHA" && for id in $(python3 -c "import json; print(' '.join(sorted(json.load(open('deployment/lanes.json'))['lanes'])))"); do
  r=$(release_row . "$id") && set -- $r && echo "build/$2" || echo "RELEASE-ROW-FAILED:$id"; done | sort -u | tr '\n' ' ')
case "$SO" in ""|*RELEASE-ROW-FAILED*) echo "release_build: could not derive every adapter from deployment/lanes.json at $SHA: $SO" >&2; exit 1 ;; esac
echo "release_build: adapters from deployment/lanes.json at $SHA: $SO"
KERNELS=$(for adapter in $SO; do printf '%s.kernels ' "${adapter#build/}"; done)
ssh -o BatchMode=yes rtx5090 "mkdir -p $HUB_WORK/src $HUB_WORK/logs" < /dev/null
scp -q "$S/src-$SHA.tar" "rtx5090:$HUB_WORK/src/rp-src-$SHA.tar"
ssh -o BatchMode=yes rtx5090 "rm -rf $HUB_WORK/api-build-$SHA && mkdir -p $HUB_WORK/api-build-$SHA && tar -C $HUB_WORK/api-build-$SHA -xf $HUB_WORK/src/rp-src-$SHA.tar && echo $SHA > $HUB_WORK/api-build-$SHA/SOURCE_COMMIT && cd $HUB_WORK/api-build-$SHA && export PATH=/usr/local/cuda/bin:\$PATH && { make -j16 build/sparkpipe_model_api build/sparkpipe_tokenize_prompt $SO > $HUB_WORK/logs/api-$SHA.out 2>&1; rc=\$?; echo API-RC=\$rc; exit \$rc; }" < /dev/null &
API_PID=$!
ssh -o BatchMode=yes "$HOST" "mkdir -p ~/build-rp" < /dev/null
scp -q "$S/src-$SHA.tar" "$HOST:build-rp/src-$SHA.tar"
FW_RC=0
ssh -o BatchMode=yes "$HOST" "cd ~/build-rp && rm -rf fw-$SHA-src && mkdir -p fw-$SHA-src && tar -C fw-$SHA-src -xf src-$SHA.tar && echo $SHA > fw-$SHA-src/SOURCE_COMMIT && cd fw-$SHA-src && export PATH=/usr/local/cuda/bin:\$PATH && { make -j8 $NODE $SO > ../fw-$SHA.out 2>&1; rc=\$?; echo FW-RC=\$rc; exit \$rc; }" < /dev/null || FW_RC=$?
API_RC=0
wait "$API_PID" || API_RC=$?
ssh -o BatchMode=yes "$HOST" "grep -n -E ' error|Error ' ~/build-rp/fw-$SHA.out | head -5 || true" < /dev/null
ssh -o BatchMode=yes rtx5090 "grep -n -E ' error|Error ' $HUB_WORK/logs/api-$SHA.out | head -5 || true" < /dev/null
[ "$FW_RC" -eq 0 ] || { echo "release_build: remote firmware make failed (rc=$FW_RC)" >&2; exit 1; }
[ "$API_RC" -eq 0 ] || { echo "release_build: remote API make failed (rc=$API_RC)" >&2; exit 1; }
ssh -o BatchMode=yes rtx5090 "cd $HUB_WORK/api-build-$SHA/build && sha256sum sparkpipe_model_api sparkpipe_tokenize_prompt *.so runtime_libs/libsparkpipe_device_nvrm.so | cut -c1-16,65- > ../SHA16" < /dev/null
HUB_FILES="build/sparkpipe_model_api build/sparkpipe_tokenize_prompt $NVRM_RUNTIME"
FW_DIR=build
API_DIR=build
if [ "${HOSTED:-0}" = 1 ]; then
  ssh -o BatchMode=yes "$HOST" "cd ~/build-rp/fw-$SHA-src && export PATH=/usr/local/cuda/bin:\$PATH && make hosted-release-gate HOSTED_RELEASE_FILES='$NODE $SO' HOSTED_RELEASE_GATE_FLAGS=--deploy" < /dev/null || { echo "release_build: the hosted release gate refused the node files of $SHA; nothing is written to $OUT" >&2; exit 1; }
  ssh -o BatchMode=yes rtx5090 "cd $HUB_WORK/api-build-$SHA && export PATH=/usr/local/cuda/bin:\$PATH && make hosted-release-gate HOSTED_RELEASE_FILES='$HUB_FILES $SO' HOSTED_RELEASE_GATE_FLAGS=--deploy" < /dev/null || { echo "release_build: the hosted release gate refused the hub API files of $SHA; nothing is written to $OUT" >&2; exit 1; }
  ssh -o BatchMode=yes rtx5090 "cd $HUB_WORK/api-build-$SHA/build/hosted_release_root/build && sha256sum sparkpipe_model_api sparkpipe_tokenize_prompt *.so runtime_libs/*.so | cut -c1-16,65- > ../../../SHA16" < /dev/null
  FW_DIR=build/hosted_release_root/build
  API_DIR=build/hosted_release_root/build
fi
MISSING=$(ssh -o BatchMode=yes "$HOST" "cd ~/build-rp/fw-$SHA-src/$FW_DIR && for k in $KERNELS; do ls \$k/*.cubin > /dev/null 2>&1 || echo \$k; done" < /dev/null)
[ -z "$MISSING" ] || { echo "release_build: the adapters of $SHA were built without their kernels directories:" $MISSING "; nothing is written to $OUT" >&2; exit 1; }
rm -rf "$OUT" && mkdir -p "$OUT" && ssh -o BatchMode=yes "$HOST" "cd ~/build-rp/fw-$SHA-src/$FW_DIR && tar cf - $(echo $NODE $SO | sed 's#build/##g') $KERNELS" < /dev/null | tar -C "$OUT" -xf - && echo "$SHA" > "$OUT/SOURCE_COMMIT" && (cd "$OUT" && FILES="$(echo $NODE $SO | sed 's#build/##g') $(find $KERNELS -type f | sort | tr '\n' ' ')" && shasum -a 256 $FILES | cut -c1-16,65- > SHA16 && shasum -a 256 $FILES > SHA256SUMS) && wc -l < "$OUT/SHA16" && echo "FW-DIR $OUT" && echo "APIB $HUB_WORK/api-build-$SHA/$API_DIR"
