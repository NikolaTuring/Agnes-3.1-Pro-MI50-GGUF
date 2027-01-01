---
license: other
license_name: qwen-community-license-1.0
license_link: LICENSE
library_name: gguf
pipeline_tag: image-text-to-text
base_model:
  - Agnes-AI/Agnes-3.1-Pro
base_model_relation: quantized
language:
  - en
  - de
  - zh
tags:
  - agnes-3.1-pro
  - agnes-ai
  - gguf
  - imatrix
  - quantized
  - llama.cpp
  - qwen4exp
  - vision-language
  - vulkan
  - rocm
  - mi50
---

# Agnes-3.1-Pro-MI50-GGUF

Custom **`imatrix`-calibrated multi-precision hybrid GGUF** quantization + **51B host-RAM PLE n-gram shards (`Q8_0` & `Q4_0`)** + **`F16` Qwen3-VL Vision projector (`mmproj`)** of [`Agnes-AI/Agnes-3.1-Pro`](https://huggingface.co/Agnes-AI/Agnes-3.1-Pro) (`~198B` total: `146.5B` 56-layer MoE language backbone with `~8.3B` active/tok + `51B` PLE n-gram table + `0.45B` ViT).

Specifically engineered by **Nikola Turing** for **`3× 32 GB HBM2 GPUs (96 GiB VRAM)` + `125 GiB` DDR4 System RAM** running a **full `265k` (`-c 266240`) context window** with **0 % CPU MoE offloading** in `llama.cpp`.

- **GitHub Toolkit, Patches & Launch Scripts:** [NikolaTuring/Agnes-3.1-Pro-MI50-GGUF](https://github.com/NikolaTuring/Agnes-3.1-Pro-MI50-GGUF)
- **Hugging Face Weights:** [NikolaTuring/Agnes-3.1-Pro-MI50-GGUF](https://huggingface.co/NikolaTuring/Agnes-3.1-Pro-MI50-GGUF)

---

## Hybrid Multi-Precision Architecture (`77.66 GiB`, `4.5534 BPW` Backbone)

Instead of uniform 4-bit quantization, every tensor class is pinned to the precision where it matters most for long-context agentic coding and `265k` sparse retrieval:

| Component | Precision | Tensor Count | Role / Placement |
| :--- | :--- | --: | :--- |
| **QSA 265k Sparse Indexers** (`blk.{3,7,...,55}.indexer.{q,k}_proj.weight`) | **`BF16`** | `28` | GPU VRAM — lossless 16-bit sparse block selection over `265k` tokens |
| **PLE Conv1D** (`blk.1.ple_conv1d.weight`) | **`F16`** | `1` | GPU VRAM — lossless (`80 KiB`) |
| **Norms, Routers, SSM Params** (`*_norm`, `ffn_gate_inp*`, `ssm_a`, `ssm_dt`, `ssm_conv1d`) | **`F32`** | `452` | GPU VRAM — prevents drift across 56 hyper-connected blocks |
| **Sensitive Trunk** (`token_embd`, `output`, `output_hc_*`, `attn_*`, `ssm_*`, `hc_*`, `ple_key`, `ple_value`, `ffn_*_shexp`) | **`Q8_0`** | `580` | GPU VRAM — near-lossless routing, attention, hyper-connections & shared experts |
| **MoE Down-Projections + 17 Anchor & Global-Attn Layers** (`blk.{0,1,3,7,11,15,19,23,27,31,35,39,43,47,51,54,55}`) | **`IQ4_NL`** (`imatrix`) | `90` | GPU VRAM — higher precision & fast decode kernel on all 56 `down` + all 14 global QSA layers |
| **Interior MoE Gate/Up Experts** (39 delta-linear layers) | **`IQ4_XS`** (`imatrix`) | `78` | GPU VRAM — calibrated over **`100 × 512 = 51,200` tokens** |
| **Vision Projector (`mmproj-Agnes-3.1-Pro-F16.gguf`)** | **`F16`** (`0.842 GiB`) | — | GPU VRAM — unmodified 27-layer Qwen3-VL ViT |
| **51B PLE N-Gram Table (`Agnes-3.1-Pro-PLE-Q8_0.gguf`)** | **`Q8_0`** (`50.664 GiB`) | `1` | **Host DDR4 RAM** (`-ot "per_layer_token_embd.weight=CPU"` — pure `O(1)` gather) |
| **51B PLE Compact Variant (`Agnes-3.1-Pro-PLE-Q4_0.gguf`)** | **`Q4_0`** (`26.822 GiB`) | `1` | **Host DDR4 RAM** — compact option for 64 GB RAM machines |

---

## Verified Quality & Speed Benchmarks

- **Base `llama.cpp` commit:** `1579b02545274244eb159d204218d8dfab37baf0` + `patches/llama-cpp-agnes-3.1-pro.patch`
  - Adds `AgnesProForConditionalGeneration` / `AgnesProForCausalLM` and `AgnesMoe*` aliases to `qwen4exp`.
  - Maps `agnes_delta_attention` → `linear_attention` and `agnes_global_attention` → `full_attention`.
  - Automatically detects stripped MTP weights (`mtp_num_hidden_layers: 1` with `0` `mtp.*` tensors) and disables MTP cleanly (`no_mtp=True`, `block_count=56`).
  - Sanitized `Agnes-3.1-Pro.imatrix.gguf` (`3,536` tensors, removed the 4 broken `blk.1.ple_conv1d.weight.*` entries that trigger an upstream `llama-quantize` shape-mismatch abort).
- **Calibration (`imatrix`):** `100 × 512 = 51,200` tokens covering Python, Rust, TypeScript, C++20/Vulkan GLSL, Bash/Systemd/SQL, agentic diffs & tool calling, OpenSCAD/Three.js/CAD math, physics/electronics, and bilingual EN/DE technical prose (99%+ expert activation coverage across routed experts).
- **WikiText-2 Evaluation (`32 × 512 = 16,384` tokens, `PLE-Q8_0` in host RAM):**

| Build | Backbone Size | BPW | WikiText-2 PPL | ΔPPL vs `Q8_0` | Mean KLD | Median KLD | Same Top-1 |
| :--- | --: | --: | --: | --: | --: | --: | --: |
| `Q8_0` reference | `145.18 GiB` | `8.5134` | **`2.5009 ± 0.0540`** | — | — | — | — |
| **`Agnes-3.1-Pro-MI50-96G-IQ4_XS`** | **`77.66 GiB`** | **`4.5534`** | **`2.5114`** | **`+0.419 %`** | **`0.063567`** | **`0.006391`** | **`92.659 ± 0.289 %`** |

- **Sanity Generation (`4× NVIDIA A40`, single-turn coding prompt with `<think>` reasoning):**
  - Prompt eval: **`248.1 tok/s`** · Generation: **`43.9 tok/s`**

### Live `3× AMD Instinct MI50 32 GB` (`96 GiB` HBM2, Vulkan `RADV VEGA20`) Benchmarks (`-c 266240`, Pure `F16` KV, `PLE-Q8_0`, Vision `mmproj-F16`)

Measured live on **`llama-server` (`b13759`, commit `fb64e154a`)** with default tensor split, `-fa on`, `-ngl 999` (**0 % CPU MoE offload**), `51B` `PLE-Q8_0` mmap'd in `125 GiB` DDR4-2400 ECC host RAM (`-ot "per_layer_token_embd.weight=CPU"`), and **`mmproj-Agnes-3.1-Pro-F16.gguf`** active on GPU:

| Benchmark | Prompt Tokens | Prefill Speed | Generated Tokens | Decode Speed | Verification |
| :--- | --: | --: | --: | --: | :--- |
| **DE/EN Rust/Vulkan + `<think>` (`pp666`)** | `666` | **`93.47 tok/s`** | `192` | **`15.28 tok/s`** | Coherent `<think>` trace |
| **Long-Context Retrieval (`pp2828`)** | `2,828` | **`168.21 tok/s`** | `96` | **`15.58 tok/s`** | Exact needle match (`NODE-DELTA-7429`) |
| **Multimodal Vision (`mmproj-F16`, `512×256` PNG)** | `162` | **`25.03 tok/s`** | `85` | **`15.85 tok/s`** | Exact DE color/layout recognition |

| Resource | Measured Allocation (Idle `265k`) | Post-Vision Peak | Capacity | Headroom |
| :--- | --: | --: | --: | --: |
| **GPU 0 (MI50, Vulkan0)** | `30.079 GiB` (`94.0 %`) | `30.162 GiB` | `31.984 GiB` | `1.822 GiB` |
| **GPU 1 (MI50, Vulkan1)** | `29.509 GiB` (`92.3 %`) | `29.555 GiB` | `31.984 GiB` | `2.429 GiB` |
| **GPU 2 (MI50, Vulkan2)** | `28.840 GiB` (`90.2 %`) | `28.875 GiB` | `31.984 GiB` | `3.109 GiB` |
| **Total GPU VRAM (`3× MI50`)** | **`88.428 GiB`** (`92.2 %`) | **`88.592 GiB`** | **`95.952 GiB`** | **`7.360 GiB`** |
| **Host DDR4 RAM (`PLE-Q8_0` mmap)** | `115 GiB` available | `114.55 GiB` available (`VmRSS 2.60 GiB`) | `125.51 GiB` | `0.002 GiB` swap |

---

## `265k` Context (`-c 266240`) VRAM Budget on `3× 32 GB HBM2` (`96.0 GiB`)

Because **42 of 56 layers** use constant-state gated delta linear attention (`O(1)` recurrent state, `~0.13 GiB` total) and only **14 layers** store full KV (`num_key_value_heads=2`, `head_dim=256`) + pooled QSA indexer keys (`128 × 2`):

| Allocation | Pure `F16` KV+IDX | `Q8_0` KV+IDX |
| :--- | --: | --: |
| Language Backbone (2 native GGUF shards) | `77.66 GiB` | `77.66 GiB` |
| Vision Encoder (`mmproj-F16`) | `0.84 GiB` | `0.84 GiB` |
| `265k` Context (`-c 266240`, 14 QSA + 42 linear layers) | `9.02 GiB` | `4.85 GiB` |
| Vulkan Compute Buffers (est.) | `~3.00 GiB` | `~3.00 GiB` |
| **Total GPU VRAM (`3× 32 GB = 96.0 GiB`)** | **`~90.52 GiB`** | **`~86.35 GiB`** |

> **Measured live on `3× MI50 32 GB` (Vulkan `RADV VEGA20`, `-c 266240`, pure `F16` KV + `mmproj-F16`):** **`88.43 / 95.95 GiB`** idle (`30.08 / 29.51 / 28.84 GiB` across GPUs 0–2) and **`88.59 / 95.95 GiB`** post-Vision — leaving **`7.36 GiB` free HBM2** with default split and no quantized KV required!

---

## Quick Start (`llama-server`, `265k` Context, Split GGUF Shards)

Pass only shard `-00001-of-00002.gguf` to `-m`; `llama.cpp` loads shard 2 automatically:

```bash
GGML_VK_VISIBLE_DEVICES=0,1,2 llama-server \
  -m ./Agnes-3.1-Pro-MI50-96G-IQ4_XS-00001-of-00002.gguf \
  --ple ./Agnes-3.1-Pro-PLE-Q8_0.gguf \
  --mmproj ./mmproj-Agnes-3.1-Pro-F16.gguf \
  -ot "per_layer_token_embd.weight=CPU" \
  -ngl 999 -fa on -c 266240 -np 1 -b 2048 -ub 512 -t 4 \
  --host 127.0.0.1 --port 8080 --alias Agnes-3.1-Pro-MI50-265k
```

*(For 64 GB RAM systems, replace `--ple ./Agnes-3.1-Pro-PLE-Q8_0.gguf` with `--ple ./Agnes-3.1-Pro-PLE-Q4_0.gguf`. If one GPU approaches 31.5 GiB due to embedding/LM-head/`mmproj` placement, add `-ctk q8_0 -ctv q8_0` or tune `--tensor-split`.)*

---

## License & Attribution

Quantization recipe, converter patch, and evaluation by **Nikola Turing**. Original model weights © Agnes AI, distributed under the **Qwen Community License 1.0** (see [`LICENSE`](LICENSE)). Relation to base model: quantization only — no weights were trained or fine-tuned.
