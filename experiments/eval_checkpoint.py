"""
One-command verification script for released Ledger BF16 checkpoints.

Examples:
  # RULER 8k -> 128k (zero-calibration indirect retrieval)
  python experiments/eval_checkpoint.py --task ruler --ckpt ledger_ruler_8k_s0.pt --lengths 8192 131072

  # RULER 32k -> 256k (100% indirect retrieval)
  python experiments/eval_checkpoint.py --task ruler --ckpt ledger_ruler_32k_s2.pt --lengths 131072 262144

  # FWE / CWE zero-calibration aggregation
  python experiments/eval_checkpoint.py --task fwe --ckpt ledger_fwe_15k_s0.pt
  python experiments/eval_checkpoint.py --task cwe --ckpt ledger_cwe_30k_s0.pt

  # PG19 24L language modeling & 64k zero-calibration extrapolation
  python experiments/eval_checkpoint.py --task pg19 --layers 24 --ckpt ledger_pg19_24L_s0.pt

If `--ckpt` is not found locally, it is automatically downloaded from Hugging Face
(`1i23uy419234102/Ledger`) via `huggingface_hub`.
"""
import argparse
import json
import os
import random
import numpy as np
import torch

from experiments.ruler_8k_extrap import UnifiedLedgerModel, Llama2RulerGenerator, evaluate_ruler
from experiments.agg_fwe_cwe import AggGenerator, evaluate_agg
from experiments.pg19_lm import FullAttnModel, eval_pg19_full


def resolve_ckpt(ckpt: str, hf_repo: str) -> str:
    if os.path.exists(ckpt):
        return ckpt
    from huggingface_hub import hf_hub_download
    print(f"Downloading {ckpt} from hf://{hf_repo} ...", flush=True)
    return hf_hub_download(repo_id=hf_repo, filename=ckpt)


def main():
    ap = argparse.ArgumentParser(description="Verify released Ledger checkpoints.")
    ap.add_argument("--task", required=True, choices=["ruler", "fwe", "cwe", "pg19"])
    ap.add_argument("--mode", default="crope_logn", choices=["crope_logn", "full_attn"])
    ap.add_argument("--ckpt", required=True, help="Local path or filename in Hugging Face repo")
    ap.add_argument("--hf-repo", default="1i23uy419234102/Ledger")
    ap.add_argument("--layers", type=int, default=12, choices=[6, 12, 24])
    ap.add_argument("--lengths", type=int, nargs="+", default=None)
    ap.add_argument("--rows", type=int, default=None, help="Override eval rows/windows per length")
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--words", default="experiments/ruler_words.json")
    ap.add_argument("--tokenizer", default="data/llama2_tokenizer.model")
    args = ap.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = True
    ckpt_path = resolve_ckpt(args.ckpt, args.hf_repo)

    if args.mode == "full_attn":
        m = FullAttnModel(
            vocab_size=32000, n_layers=args.layers, d_model=512, n_heads=4, d_ff=1408,
            rope_base=100000.0,
        ).cuda()
    else:
        m = UnifiedLedgerModel(
            vocab_size=32000, n_layers=args.layers, d_model=512, n_heads=4, d_ff=1408,
            W=512, mode="crope_logn", tie=False, rope_base=100000.0,
        ).cuda()
    sd = torch.load(ckpt_path, map_location="cuda", weights_only=True)
    m.load_state_dict(sd)
    m.eval()

    results = {"task": args.task, "mode": args.mode, "ckpt": args.ckpt, "layers": args.layers, "metrics": {}}

    if args.task == "ruler":
        data_dir = args.data_dir or "data/fw30m_l2"
        va = np.memmap(os.path.join(data_dir, "val_l2.bin"), dtype=np.uint16, mode="r")
        gen = Llama2RulerGenerator(va, args.words, args.tokenizer)
        lens = args.lengths or [8192, 32768, 131072]
        for T in lens:
            nr = args.rows if args.rows is not None else (40 if T <= 131072 else (16 if T == 262144 else 8))
            acc = evaluate_ruler(m, gen, T, nb=64, n_queries=16, n_rows=nr, dense=False, yarn_scale=1.0)
            results["metrics"][f"{T // 1024}k_nb64"] = acc
            print(f"  [RULER] {T // 1024}k_nb64 = {acc:.2f}% ({nr * 16} q)", flush=True)

    elif args.task in ("fwe", "cwe"):
        gen = AggGenerator(args.words, args.tokenizer)
        lens = args.lengths or [4096, 8192, 16384, 32768]
        nr = args.rows if args.rows is not None else 200
        for T in lens:
            r = evaluate_agg(m, gen, args.task, T, n_rows=nr, seed=12345)
            results["metrics"][f"{T // 1024}k"] = r
            print(f"  [{args.task.upper()}] {T // 1024}k = {json.dumps(r)} ({nr} rows)", flush=True)

    elif args.task == "pg19":
        data_dir = args.data_dir or "data/pg19_l2"
        va = np.memmap(os.path.join(data_dir, "val_pg19_l2.bin"), dtype=np.uint16, mode="r")
        lens = args.lengths or [8192, 65536]
        for T in lens:
            nw = args.rows if args.rows is not None else (512 if T == 8192 else (128 if T == 16384 else (64 if T == 32768 else 32)))
            res_pg = eval_pg19_full(m, va, T, nw, detailed=False)
            ppl = res_pg["ppl"] if isinstance(res_pg, dict) else float(res_pg)
            results["metrics"][f"{T // 1024}k_ppl"] = ppl
            print(f"  [PG19 {args.layers}L] {T // 1024}k PPL = {ppl:.2f} ({nw} windows)", flush=True)

    print(f"=== VERIFY DONE === {json.dumps(results)}", flush=True)


if __name__ == "__main__":
    main()
