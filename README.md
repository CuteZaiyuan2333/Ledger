# Ledger: Sublinear KV-Cache Attention via Token Last Occurrences

> **Forget the token, retain the information.**

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25079615.svg)](https://doi.org/10.5281/zenodo.25079615)
[![Hugging Face Checkpoints](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Checkpoints-ffd21e.svg)](https://huggingface.co/1i23uy419234102/Ledger)
[![Paper PDF](https://img.shields.io/badge/Paper-PDF%20(v1.0.0)-b31b1b.svg)](https://github.com/Mr-Skeleton-Max/Ledger/releases/download/v1.0.0/Ledger_Preprint_v1.pdf)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Release](https://img.shields.io/badge/Release-v1.0.0-brightgreen.svg)](https://github.com/Mr-Skeleton-Max/Ledger/releases/tag/v1.0.0)

Official implementation, Triton/CUDA kernels, and experimental archive for **Ledger: Sublinear KV-Cache Attention via Token Last Occurrences** (Yuyue Li, National Elite Institute of Engineering, Chongqing University).

| **1,125×** KV Reduction | **90.3%** at 16× Zero-Calib | **+0.85% / 16.91** PG19 PPL | **5.5× / 6.71×** on A100 |
| :---: | :---: | :---: | :---: |
| Qwen3 cache grows only `1.89×` from 1M to 64M | 8k-trained → 128k nb64 (`90.0%` at 256k from 32k) | 24L 8k gap; beats Oracle-calib Full (17.13) at 64k | 128k fwd attention vs FA2 / 4-stream decode |

<p align="center">
  <img src="assets/overview.png" width="96%" alt="Overview of Ledger (Figure 1)"/>
</p>

## How Ledger Works

Most long-context efficiency methods either **keep a full $O(T)$ KV cache** while selecting top-$K$ blocks per query (e.g., NSA, MoBA, Quest), or **compress history into a fixed-size recurrent state** (e.g., Mamba-2, linear attention) that struggles on dense multi-binding recall, or **evict KV entries heuristically at inference time** (e.g., H2O, StreamingLLM, TOVA) without training the network to route around eviction.

**Ledger** takes a different route — it replaces indefinite retention with a simple, causal, **token-recurrence access rule shared across all layers and heads**, and trains the Transformer end-to-end to route information through surviving relays:

1. **Last-Occurrence Access Rule & Permanent KV Deletion**:  
   At step $t$, each query reads a local sliding window of width $W$ plus the **most recent occurrence of every token type** seen in the prefix. Once an older occurrence of a token exits the local window and that token type recurs, its KV entry is **permanently deleted** ($R(t+1) \subseteq R(t) \cup \{t+1\}$) — it never re-enters the cache. By Heaps' law on BPE streams, the live KV cache grows strictly **sublinearly** with context length: on Qwen3-tokenized text from **1M to 64M tokens**, Ledger's cache grows only **$1.89\times$** (`31,602 → 59,671` entries, just **$1/1{,}125$** of full attention).

2. **Cross-Layer Relays (`B → D → Q`) — "Forget the Token, Retain the Information"**:  
   Why doesn't permanently deleting high-frequency tokens (such as single digits in a 7-digit value) destroy information? While a value token $B$ is still inside the local window $W$, surrounding rarer tokens $D$ read $B$ in early layers and fold its content into their own hidden states. Even after every original occurrence of $B$ is overwritten and permanently deleted, deeper layers read $D$ directly across hundreds of thousands of tokens.  
   - **Strict indirect-retrieval audit**: On 256k (`320/320`) and 512k (`160/160`) RULER queries, **100.0% of original value tokens are permanently deleted** before answer time, yet Ledger still achieves **90.0% / 70.6%** exact match purely via cross-layer relays.

3. **Zero-Calibration Streaming Extrapolation (Split-Horizon Scoring)**:  
   Post-hoc RoPE scaling methods (YaRN, NTK, PI) require knowing the target length $L_{\text{test}}$ in advance, warp cached keys across lengths, and degrade proximal recall (dropping from `98.3%` to `85.4%` at 128k). Ledger keeps cached keys **strictly immutable** by pairing its reading rule with **Split-Horizon Scoring** inside a single fused Triton kernel (`pte/split_horizon.py`):
   - **Undamped global content channel** (NoPE half of each head) for distance-invariant relay lookup;
   - **Fixed-frequency distance-damped rotary channel** ($2^{-\Delta_{ij}/\tau_h}$ on the RoPE half) for sharp local order without long-range phase drift;
   - **Query-side live-count LogN scaling** ($\beta(n_i) = \max(1, \log_2 n_i / \log_2 N_{\mathrm{ref}})$) computed dynamically from the exact number of live Ledger entries $n_i$.  
   Result: **zero extra parameters, zero key mutation, and zero test-time calibration** from 8k all the way to 512k.

<p align="center">
  <img src="assets/extrapolation.png" width="92%" alt="Zero-Calibration Extrapolation Comparisons (Figure 4)"/>
</p>

## Key Results

| Benchmark | Setting | Ledger (Zero Calibration) | Baseline / Reference |
|---|---|---|---|
| **KV Cache Growth** | Qwen3 text, $1\text{M} \to 64\text{M}$ | **$1.89\times$** ($1/1{,}125$ of full) | Full attention: $64\times$ |
| **RULER nb64 Extrapolation** | 8k-trained $\to$ 128k ($16\times$) | **90.3%** (3-seed mean) | Standard RoPE: 9.2% / +LogN: 11.4% |
| **RULER nb64 Extrapolation** | 32k-trained $\to$ 256k / 512k | **90.0% / 70.6%** (100% indirect) | — |
| **128k Proximal Recall** | Targets $\le 512$ / $\le 8\text{k}$ in 128k bg | **97.9% / 99.5%** (32k: **99.7%**) | Calib. RoPE: 85.4% (down from 98.3%) |
| **PG19 Language Modeling** | 24L, 1B tokens, 8k / 64k PPL | **17.40 (+0.85%) / 16.91** | Oracle-calib. Full at 64k: 17.13 |
| **Hardware Efficiency (A100)** | 128k attention kernel / 4-stream decode | **$5.5\times$ fwd ($4.0\times$ bwd) / $6.71\times$** | FlashAttention-2 / Full KV |

## Repository Structure

```text
Ledger/
├── pte/                     # Core Ledger/PTE library
│   ├── visibility.py        # Last-occurrence reading intervals I(s) = [s, r(s)] & index builder
│   ├── split_horizon.py     # Fused Triton forward/backward kernel for Split-Horizon Scoring
│   ├── kernel.py            # Block-tiled Triton Ledger attention kernel
│   ├── kernel_cuda.py       # CUDA kernel bindings & C++/CUDA sources in pte/csrc/
│   ├── decode.py            # Incremental decoding with permanent KV deletion (Algorithm 1)
│   ├── model.py             # Ledger Transformer modules
│   ├── measure/             # Graph radius & effective-cut (max-flow / bipartite matching) tools
│   └── serve/               # vLLM serving integration & concurrent decoding utilities
├── experiments/             # Paper reproduction scripts (Tables 2–6 & Appendices F–I)
│   ├── prepare_data.py      # One-command Llama-2 32k uint16 dataset builder (FineWeb-Edu & PG19)
│   ├── eval_checkpoint.py   # One-command GPU verifier for released Hugging Face BF16 checkpoints
│   ├── ruler_8k_extrap.py   # 8k curriculum, 128k–512k extrapolation, and FineWeb-Edu width scaling
│   ├── ruler_16k_32k.py     # 16k/32k zero-calibration continuation (+2k steps without YaRN)
│   ├── ruler_proximal_128k.py # 128k-background proximal recall audit (<=512 and <=8k targets)
│   ├── agg_fwe_cwe.py       # Frequent/Common Words Extraction (FWE/CWE)
│   ├── pg19_lm.py           # 3-seed PG19 1B-token language modeling (6L / 12L / 24L)
│   └── ruler_words.json     # Word list for RULER / FWE / CWE generators
├── results/                 # Raw JSON outputs backing all paper tables and figures
└── tests/                   # Unit and GPU correctness tests
```

## Installation

```bash
git clone https://github.com/Mr-Skeleton-Max/Ledger.git
cd Ledger
pip install -e .
```

Requirements: Python >= 3.10, PyTorch >= 2.4, Triton >= 3.0, and a CUDA GPU (Ampere / Ada / Hopper recommended).

## Quick Start

### 1. Computing Last-Occurrence Reading Intervals

```python
import torch
from pte.visibility import expiry, nocc_x
from pte.kernel import Index

tokens = torch.randint(0, 32000, (1, 8192), device="cuda")
r_s = expiry(tokens, W=512)           # Closed readable intervals I(s) = [s, r(s)]
index = Index.build(tokens, W=512)    # Shared across all layers and attention heads
```

### 2. 30-Second Verification with Pretrained Checkpoints (Hugging Face)

We release **10 GPU-verified BF16 checkpoints** (6 **Ledger** models + 4 matched **Full Attention** controls) together with the bundled held-out validation files (`eval_data/val_l2.bin`, `eval_data/val_pg19_l2.bin`, `eval_data/ruler_words.json` — only **42 MB total**) at [`1i23uy419234102/Ledger`](https://huggingface.co/1i23uy419234102/Ledger). You can verify every headline result directly on GPU without downloading or preprocessing full training corpora:

| Task | Ledger Checkpoint | Matched Full-Attention Control |
| :--- | :--- | :--- |
| **RULER 8k → 128k** (12L, 71.3M) | `ledger_ruler_8k_s0.pt` | `full_ruler_8k_s0.pt` |
| **RULER 32k → 256k / 512k** (12L, 71.3M) | `ledger_ruler_32k_s2.pt` | *(8k control + YaRN in paper)* |
| **16-Hop Variable Tracking & Single-Needle** (12L, 71.3M) | `ledger_vt16_8k_s0.pt` | *(Table 2: Full 99.7% vs Ledger 100%)* |
| **FWE 4k → 32k** (12L, 71.3M) | `ledger_fwe_15k_s0.pt` | `full_fwe_15k_s0.pt` |
| **CWE 4k–16k → 32k** (12L, 71.3M) | `ledger_cwe_30k_s0.pt` | `full_cwe_15k_s0.pt` |
| **PG19 1B-tok 8k / 64k PPL** (24L, 109.9M) | `ledger_pg19_24L_s0.pt` | `full_pg19_24L_s0.pt` |

```bash
pip install huggingface_hub

# Download bundled 42 MB eval_data/ and ungated Llama-2 32k tokenizer.model
python -c "
import os, shutil
from huggingface_hub import hf_hub_download
for repo, fn, dst in [
    ('1i23uy419234102/Ledger', 'eval_data/val_l2.bin', 'data/fw30m_l2/val_l2.bin'),
    ('1i23uy419234102/Ledger', 'eval_data/val_pg19_l2.bin', 'data/pg19_l2/val_pg19_l2.bin'),
    ('NousResearch/Llama-2-7b-hf', 'tokenizer.model', 'data/llama2_tokenizer.model'),
]:
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    shutil.copy(hf_hub_download(repo, fn), dst)
"

# Auto-downloads checkpoints from Hugging Face and verifies on GPU:
PYTHONPATH=.:experiments python experiments/eval_checkpoint.py --task ruler --mode crope_logn --ckpt ledger_ruler_8k_s0.pt --lengths 8192 131072
PYTHONPATH=.:experiments python experiments/eval_checkpoint.py --task ruler --mode crope_logn --ckpt ledger_ruler_32k_s2.pt --lengths 131072 262144
PYTHONPATH=.:experiments python experiments/eval_checkpoint.py --task pg19  --mode crope_logn --layers 24 --ckpt ledger_pg19_24L_s0.pt --lengths 8192 65536
PYTHONPATH=.:experiments python experiments/eval_checkpoint.py --task pg19  --mode full_attn  --layers 24 --ckpt full_pg19_24L_s0.pt   --lengths 8192 65536
```

### 3. Preparing Full Training Datasets

```bash
# Downloads Llama-2 32k tokenizer.model (if absent) and builds uint16 binary shards
# under data/fw30m_l2/ (FineWeb-Edu) and data/pg19_l2/ (PG19)
python experiments/prepare_data.py --dataset all --out-dir data
```

### 4. Reproducing Paper Experiments

```bash
# 8k-trained Split-Horizon retrieval & 128k–512k zero-calibration extrapolation (Table 2 & 3)
python experiments/ruler_8k_extrap.py --task ruler --mode crope_logn --seed 0 --out results/ruler_s0.json

# 16k/32k continuation without YaRN (Table 3)
python experiments/ruler_16k_32k.py --init /path/to/8k_ckpt.pt --out results/horizon_16k_32k.json

# Multi-position aggregation: FWE / CWE (Table 4)
python experiments/agg_fwe_cwe.py --task fwe --mode crope_logn --steps 15000 --out results/fwe.json

# PG19 1B-token language modeling & 64k extrapolation (Table 5)
python experiments/pg19_lm.py --mode crope_logn --layers 24 --seed 0 --out results/pg19_24L_s0.json
```

All raw experimental logs (`*.json`) used to generate the tables and figures in the paper are archived under [`results/`](results/).

## Citation

```bibtex
@misc{li2026ledger,
  title={Ledger: Sublinear KV-Cache Attention via Token Last Occurrences},
  author={Li, Yuyue},
  year={2026},
  publisher={Zenodo},
  doi={10.5281/zenodo.25079615},
  url={https://doi.org/10.5281/zenodo.25079615}
}
```

## License

This project is licensed under the [Apache License 2.0](LICENSE).
