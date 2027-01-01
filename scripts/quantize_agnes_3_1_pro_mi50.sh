#!/usr/bin/env bash
# Reproducible Agnes-3.1-Pro custom multi-precision GGUF quantization recipe
# Target: 3x 32 GB HBM2 VRAM (96 GiB) + 125 GiB host DDR4 RAM @ 265k context
# Author: Nikola Turing
set -euo pipefail

MODEL_DIR="${1:?usage: quantize_agnes_3_1_pro_mi50.sh <hf_model_dir> <llama_cpp_dir> <out_dir> <calibration_txt>}"
LLAMA_DIR="${2:?missing llama_cpp_dir}"
OUT_DIR="${3:?missing out_dir}"
CALIB_TXT="${4:?missing calibration_txt}"
NTHREADS="${NTHREADS:-16}"
PY="${PY:-python3}"

mkdir -p "${OUT_DIR}"

echo "[1/6] Export Vision projector (mmproj-F16)"
"${PY}" "${LLAMA_DIR}/convert_hf_to_gguf.py" "${MODEL_DIR}" \
  --mmproj --outtype f16 \
  --outfile "${OUT_DIR}/mmproj-Agnes-3.1-Pro-F16.gguf"

echo "[2/6] Export 51B PLE n-gram table (Q8_0 for 125 GiB RAM + compact Q4_0 for 64 GiB RAM)"
"${PY}" "${LLAMA_DIR}/convert_hf_to_gguf.py" "${MODEL_DIR}" \
  --ple-only --outtype q8_0 \
  --outfile "${OUT_DIR}/Agnes-3.1-Pro-PLE-Q8_0.gguf"

"${LLAMA_DIR}/build/bin/llama-quantize" \
  --allow-requantize \
  --tensor-type 'per_layer_token_embd\.weight=q4_0' \
  "${OUT_DIR}/Agnes-3.1-Pro-PLE-Q8_0.gguf" \
  "${OUT_DIR}/Agnes-3.1-Pro-PLE-Q4_0.gguf" \
  Q4_0 "${NTHREADS}"

echo "[3/6] Export 146.5B language backbone (BF16, --no-ple --no-mtp)"
"${PY}" "${LLAMA_DIR}/convert_hf_to_gguf.py" "${MODEL_DIR}" \
  --no-ple --no-mtp --outtype bf16 \
  --outfile "${OUT_DIR}/Agnes-3.1-Pro-Backbone-BF16.gguf"

echo "[4/6] Quantize temporary Q8_0 backbone & compute 100-chunk imatrix (51,200 tokens)"
"${LLAMA_DIR}/build/bin/llama-quantize" \
  "${OUT_DIR}/Agnes-3.1-Pro-Backbone-BF16.gguf" \
  "${OUT_DIR}/Backbone-Q8_0.gguf" \
  Q8_0 "${NTHREADS}"

"${LLAMA_DIR}/build/bin/llama-imatrix" \
  -m "${OUT_DIR}/Backbone-Q8_0.gguf" \
  --ple "${OUT_DIR}/Agnes-3.1-Pro-PLE-Q8_0.gguf" \
  -ot "per_layer_token_embd.weight=CPU" \
  -ngl 999 -fa on \
  -f "${CALIB_TXT}" \
  -c 512 --chunks 100 \
  -o "${OUT_DIR}/Agnes-3.1-Pro.imatrix.raw.gguf"

rm -f "${OUT_DIR}/Backbone-Q8_0.gguf"

echo "[5/6] Strip broken blk.1.ple_conv1d.weight.* entries from imatrix (upstream shape-check bug)"
"${PY}" - "${LLAMA_DIR}/gguf-py" "${OUT_DIR}/Agnes-3.1-Pro.imatrix.raw.gguf" "${OUT_DIR}/Agnes-3.1-Pro.imatrix.gguf" << 'PY'
import sys, numpy as np
sys.path.insert(0, sys.argv[1])
import gguf

r = gguf.GGUFReader(sys.argv[2])
w = gguf.GGUFWriter(sys.argv[3], arch="imatrix")
w.kv_data[0].pop("general.architecture", None)
w.add_string("general.type", "imatrix")
w.add_array("imatrix.datasets", list(r.fields["imatrix.datasets"].contents()))
w.add_uint32("imatrix.chunk_count", int(r.fields["imatrix.chunk_count"].contents()))
w.add_uint32("imatrix.chunk_size", int(r.fields["imatrix.chunk_size"].contents()))
w.add_array("imatrix.stats_schema", list(r.fields["imatrix.stats_schema"].contents()))

for t in r.tensors:
    if t.name.startswith("blk.1.ple_conv1d.weight."):
        continue
    arr = np.frombuffer(bytes(t.data), dtype=np.float32).reshape(tuple(reversed(t.shape.tolist()))).copy()
    w.add_tensor(t.name, arr)

w.write_header_to_file()
w.write_kv_data_to_file()
w.write_tensors_to_file()
w.close()
PY
rm -f "${OUT_DIR}/Agnes-3.1-Pro.imatrix.raw.gguf"

echo "[6/6] Quantize flagship multi-precision backbone from BF16 + imatrix and split into 2 shards"
"${LLAMA_DIR}/build/bin/llama-quantize" \
  --imatrix "${OUT_DIR}/Agnes-3.1-Pro.imatrix.gguf" \
  --token-embedding-type q8_0 \
  --output-tensor-type q8_0 \
  --tensor-type "blk\.1\.ple_conv1d\.weight=f16" \
  --tensor-type "indexer\.(q|k)_proj\.weight=f16" \
  --tensor-type "ffn_(gate|up|down)_shexp\.weight=q8_0" \
  --tensor-type "attn_(q|k|v|output|qkv|gate|qkv_gate)\.weight=q8_0" \
  --tensor-type "ssm_(out|beta|alpha|beta_alpha)\.weight=q8_0" \
  --tensor-type "hc_.*(down|up|inject).*\.weight=q8_0" \
  --tensor-type "ple_(key|value)\.weight=q8_0" \
  --tensor-type "blk\.(0|1|3|7|11|15|19|23|27|31|35|39|43|47|51|54|55)\.ffn_.*_exps\.weight=iq4_nl" \
  "${OUT_DIR}/Agnes-3.1-Pro-Backbone-BF16.gguf" \
  "${OUT_DIR}/Agnes-3.1-Pro-MI50-96G-IQ4_XS.gguf" \
  IQ4_XS "${NTHREADS}"

"${LLAMA_DIR}/build/bin/llama-gguf-split" --split-max-size 43G \
  "${OUT_DIR}/Agnes-3.1-Pro-MI50-96G-IQ4_XS.gguf" \
  "${OUT_DIR}/Agnes-3.1-Pro-MI50-96G-IQ4_XS"

echo "Done! Artifacts ready in ${OUT_DIR}"
