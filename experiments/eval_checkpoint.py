"""
One-command verification script for released Ledger BF16 checkpoints.

Examples:
  # RULER 8k -> 128k (zero-calibration indirect retrieval)
  python experiments/eval_checkpoint.py --task ruler --ckpt ledger_ruler_8k_s0.pt --lengths 8192 131072

  # RULER 32k -> 256k (100% indirect retrieval)
  python experiments/eval_checkpoint.py --task ruler --ckpt ledger_ruler_32k_s2.pt --lengths 131072 262144

  # 16-hop Variable Tracking (Table 2)
  python experiments/eval_checkpoint.py --task vt16 --ckpt ledger_vt16_8k_s0.pt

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
import string
import numpy as np
import sentencepiece as spm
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


class VT16Generator:
    """Exact 16-hop Variable Tracking generator matching Table 2."""
    def __init__(self, bg_tokens: np.ndarray, sp_model: str):
        self.bg = bg_tokens
        self.sp = spm.SentencePieceProcessor(model_file=sp_model)
        assert self.sp.vocab_size() == 32000
        self._mid = lambda s: self.sp.encode("x" + s, out_type=int)[1:]
        self.vt_q_deep_pre = self._mid("\nQ: What is the value of VAR ")
        self.vt_q_deep_mid = self._mid("?\nA: ")
        self.q_end = self._mid("\n")
        r2 = random.Random(888)
        vnames = set()
        while len(vnames) < 2000:
            vnames.add("".join(r2.choice(string.ascii_uppercase) for _ in range(5)))
        self.var_names = sorted(vnames)
        self.var_toks = {v: self._mid(v) for v in self.var_names}

    def sample_batch(self, B, T, hops=16, rng=None, dev="cuda"):
        if rng is None:
            rng = np.random.default_rng()
        max_bg = len(self.bg) - T - 64
        ids = np.zeros((B, T), dtype=np.int64)
        b_list, t_list, qid_list = [], [], []
        for bi in range(B):
            v_idx = rng.choice(len(self.var_names), size=hops + 1, replace=False)
            vs = [self.var_names[v_idx[j]] for j in range(hops + 1)]
            hv = "".join(str(int(d)) for d in rng.integers(0, 10, size=5))
            order = [self._mid(f" VAR {vs[0]} = {hv}.")]
            for j in range(hops):
                order.append(self._mid(f" VAR {vs[j + 1]} = VAR {vs[j]}."))
            q_tokens = []
            q_tokens.extend(self.vt_q_deep_pre)
            q_tokens.extend(self.var_toks[vs[-1]])
            q_tokens.extend(self.vt_q_deep_mid)
            ans = self._mid(hv)
            ans_start = len(q_tokens)
            q_tokens.extend(ans)
            q_tokens.extend(self.q_end)

            body_len = T - len(q_tokens)
            bg_s = int(rng.integers(0, max_bg))
            body = self.bg[bg_s:bg_s + body_len].tolist()
            seg = body_len // len(order)
            for i, st in enumerate(order):
                if seg >= len(st):
                    pos = i * seg + int(rng.integers(0, max(1, seg - len(st))))
                    body[pos:pos + len(st)] = st
            ids[bi, :] = (body + q_tokens)[:T]
            for j in range(len(ans)):
                b_list.append(bi)
                t_list.append(body_len + ans_start + j)
                qid_list.append(bi)
        ids_t = torch.from_numpy(ids).to(dev, non_blocking=True)
        b_t = torch.tensor(b_list, dtype=torch.long, device=dev)
        t_t = torch.tensor(t_list, dtype=torch.long, device=dev)
        y_t = ids_t[b_t, t_t]
        qid_t = torch.tensor(qid_list, dtype=torch.long, device=dev)
        return ids_t, b_t, t_t, y_t, qid_t


@torch.no_grad()
def evaluate_vt16(model, gen, T=8192, hops=16, n_rows=300, seed=12345):
    model.eval()
    rng = np.random.default_rng(seed)
    correct_q = 0
    total_q = 0
    bs = 8 if T <= 8192 else (2 if T <= 32768 else 1)
    done = 0
    while done < n_rows:
        b = min(bs, n_rows - done)
        ids, b_t, t_t, y_t, qid_t = gen.sample_batch(b, T, hops=hops, rng=rng)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits = model.answer_logits(ids, b_t, t_t)
        eq = (logits.argmax(dim=-1) == y_t)
        for q in qid_t.unique():
            total_q += 1
            if eq[qid_t == q].all().item():
                correct_q += 1
        done += b
    torch.cuda.empty_cache()
    return round(100.0 * correct_q / max(total_q, 1), 2)


def main():
    ap = argparse.ArgumentParser(description="Verify released Ledger checkpoints.")
    ap.add_argument("--task", required=True, choices=["ruler", "vt16", "fwe", "cwe", "pg19"])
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

    elif args.task == "vt16":
        data_dir = args.data_dir or "data/fw30m_l2"
        va = np.memmap(os.path.join(data_dir, "val_l2.bin"), dtype=np.uint16, mode="r")
        gen = VT16Generator(va, args.tokenizer)
        lens = args.lengths or [8192]
        nr = args.rows if args.rows is not None else 300
        for T in lens:
            acc = evaluate_vt16(m, gen, T=T, hops=16, n_rows=nr, seed=12345)
            results["metrics"][f"{T // 1024}k_vt16"] = acc
            print(f"  [VT16] {T // 1024}k_vt16 = {acc:.2f}% ({nr} q)", flush=True)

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
