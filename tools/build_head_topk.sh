#!/bin/sh
CUDA=${CUDA_HOME:-/opt/cuda}
ARCH="-gencode arch=compute_121a,code=sm_121a"
[ -x "$CUDA/bin/nvcc" ] || { echo "no nvcc at $CUDA; run tools/get_cuda.sh"; exit 2; }
cat > /tmp/lm_head_topk.cu <<'EOF'
#include "inference/kernels/head.cuh"
SparkGpuError SparkHeadTopkCheck(uint32_t tiles, uint32_t rows, SparkGpuStream stream,
	const uint16_t *normed, const uint16_t *weight, const uint32_t *token_ids,
	float *cand_score, uint32_t *cand_token, uint32_t *tok_out, float *sc_out, uint32_t hidden, uint32_t vocab)
{
	SparkGpuError err = LmHeadCandidate(tiles, rows, stream, normed, weight, token_ids, cand_score, cand_token, hidden, vocab);
	return err != SPARK_GPU_SUCCESS ? err : LmHeadCommit(rows, stream, cand_score, cand_token, tiles, tok_out, sc_out);
}
EOF
cd "$(dirname "$0")/.." || exit 1
"$CUDA/bin/nvcc" -std=c++17 $ARCH -O1 -I. -Iinclude -c /tmp/lm_head_topk.cu -o /tmp/lm_head_topk.o 2> /tmp/lm_head_topk.log || {
	grep -E "error" /tmp/lm_head_topk.log | head -5
	exit 1
}
