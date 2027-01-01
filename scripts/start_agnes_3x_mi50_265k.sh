#!/usr/bin/env bash
# Launch Agnes-3.1-Pro-MI50-96G-IQ4_XS at full 265k context on 3x 32 GB GPUs (Vulkan)
# Author: Nikola Turing
set -euo pipefail

MODEL_DIR="${MODEL_DIR:-/models/Agnes-3.1-Pro-MI50-GGUF}"
LLAMA_SERVER="${LLAMA_SERVER:-llama-server}"
PLE_FILE="${PLE_FILE:-${MODEL_DIR}/Agnes-3.1-Pro-PLE-Q8_0.gguf}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8080}"
CTX="${CTX:-266240}"
KV_TYPE="${KV_TYPE:-f16}" # Set to q8_0 for ~4.2 GiB extra VRAM headroom

export GGML_VK_VISIBLE_DEVICES="${GGML_VK_VISIBLE_DEVICES:-0,1,2}"

EXTRA_ARGS=()
if [[ "${KV_TYPE}" != "f16" ]]; then
  EXTRA_ARGS+=(-ctk "${KV_TYPE}" -ctv "${KV_TYPE}")
fi
if [[ -n "${TENSOR_SPLIT:-}" ]]; then
  EXTRA_ARGS+=(-ts "${TENSOR_SPLIT}")
fi

exec "${LLAMA_SERVER}" \
  -m "${MODEL_DIR}/Agnes-3.1-Pro-MI50-96G-IQ4_XS-00001-of-00002.gguf" \
  --ple "${PLE_FILE}" \
  --mmproj "${MODEL_DIR}/mmproj-Agnes-3.1-Pro-F16.gguf" \
  -ot "per_layer_token_embd.weight=CPU" \
  -ngl 999 -fa on -c "${CTX}" -np 1 -b 2048 -ub 512 -t 4 \
  "${EXTRA_ARGS[@]}" \
  --host "${HOST}" --port "${PORT}" \
  --alias Agnes-3.1-Pro-MI50-265k
