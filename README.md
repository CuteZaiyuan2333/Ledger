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

## Why Ledger?

Full attention retains and reads every prefix position at each decoding step, making KV-cache memory and per-step computation grow linearly with context length. **Ledger** replaces indefinite retention with a causal, token-recurrence access rule shared across all layers:

- **Last-Occurrence Access Rule & Permanent Deletion**: Each query reads a local window of width $W$ plus the most recent occurrence of every observed token type in the prefix. Once an earlier occurrence exits the window and its type recurs, its KV entry is **permanently deleted** ($R(t+1) \subseteq R(t) \cup \{t+1\}$), yielding sublinear KV-cache growth governed by Heaps' law while deeper layers recover evicted content via surviving relays.
- **Zero-Parameter Split-Horizon Scoring**: Keeps cached keys immutable (no frequency warping or test-time calibration) by combining an undamped global content channel, fixed-frequency distance-damped local rotary phases ($2^{-\Delta_{ij}/\tau_h}$), and query-side live-count LogN scaling ($\beta(n_i) = \max(1, \log_2 n_i / \log_2 N_{\mathrm{ref}})$) in a single fused Triton kernel.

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
│   ├── ruler_8k_extrap.py   # 8k curriculum, 128k–512k extrapolation, and FineWeb-Edu width scaling
│   ├── ruler_16k_32k.py     # 16k/32k zero-calibration continuation (+2k steps without YaRN)
│   ├── ruler_proximal_128k.py # 128k-background proximal recall audit (<=512 and <=8k targets)
│   ├── agg_fwe_cwe.py       # Frequent/Common Words Extraction (FWE/CWE)
│   └── pg19_lm.py           # 3-seed PG19 1B-token language modeling (6L / 12L / 24L)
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

### 2. Quick Verification with Pretrained Checkpoints (Hugging Face)

Verified BF16 checkpoints (both **Ledger** and matched **Full Attention** controls) plus bundled validation splits (`eval_data/`) are hosted at [`1i23uy419234102/Ledger`](https://huggingface.co/1i23uy419234102/Ledger):

```bash
# Auto-downloads checkpoints from Hugging Face and verifies on GPU:
PYTHONPATH=.:experiments python experiments/eval_checkpoint.py --task ruler --mode crope_logn --ckpt ledger_ruler_8k_s0.pt --lengths 8192 131072
PYTHONPATH=.:experiments python experiments/eval_checkpoint.py --task ruler --mode crope_logn --ckpt ledger_ruler_32k_s2.pt --lengths 131072 262144
PYTHONPATH=.:experiments python experiments/eval_checkpoint.py --task pg19  --mode crope_logn --layers 24 --ckpt ledger_pg19_24L_s0.pt --lengths 8192 65536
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
