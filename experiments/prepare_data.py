"""
Prepare Llama-2 32k SentencePiece uint16 binary datasets for Ledger paper reproduction.

Produces:
  1. FineWeb-Edu background & LM scaling shards (`data/fw30m_l2/`):
       - train_l2.bin (~34.5M Llama-2 tokens, uint16)
       - val_l2.bin   (~5.8M  Llama-2 tokens, uint16)
  2. PG19 1B-token LM & 64k extrapolation shards (`data/pg19_l2/`):
       - train_pg19_l2.bin (~1.31B Llama-2 tokens, uint16; matches first 10 PG19 shards)
       - val_pg19_l2.bin   (all 150 held-out validation + test books, uint16)

Usage:
  python experiments/prepare_data.py --dataset fineweb --out-dir data
  python experiments/prepare_data.py --dataset pg19    --out-dir data
  python experiments/prepare_data.py --dataset all     --out-dir data

If `--tokenizer` is not present locally, it downloads the standard 32,000-vocab
Llama-2 SentencePiece `tokenizer.model` from `NousResearch/Llama-2-7b-hf`.
"""
import argparse
import os
import time
import numpy as np
import sentencepiece as spm


def ensure_tokenizer(tok_path: str) -> spm.SentencePieceProcessor:
    if not os.path.exists(tok_path):
        from huggingface_hub import hf_hub_download
        os.makedirs(os.path.dirname(os.path.abspath(tok_path)), exist_ok=True)
        print(f"Downloading Llama-2 32k tokenizer.model -> {tok_path} ...", flush=True)
        downloaded = hf_hub_download(repo_id="NousResearch/Llama-2-7b-hf", filename="tokenizer.model")
        with open(downloaded, "rb") as src, open(tok_path, "wb") as dst:
            dst.write(src.read())
    sp = spm.SentencePieceProcessor(model_file=tok_path)
    assert sp.vocab_size() == 32000, f"Expected 32000-vocab Llama-2 tokenizer, got {sp.vocab_size()}"
    return sp


def _stream_to_uint16_bin(text_iter, sp: spm.SentencePieceProcessor, out_path: str, max_tokens: int | None):
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    t0 = time.time()
    buf = []
    total = 0
    flush_every = 2_000_000
    eos = sp.eos_id()

    with open(out_path, "wb") as f:
        for text in text_iter:
            if not text:
                continue
            ids = sp.encode(text, out_type=int)
            ids.append(eos)
            buf.extend(ids)
            if max_tokens is not None and total + len(buf) >= max_tokens:
                need = max_tokens - total
                np.asarray(buf[:need], dtype=np.uint16).tofile(f)
                total += need
                buf.clear()
                break
            if len(buf) >= flush_every:
                np.asarray(buf, dtype=np.uint16).tofile(f)
                total += len(buf)
                buf.clear()
                print(f"  -> {out_path}: {total / 1e6:.2f}M tokens ({time.time() - t0:.1f}s)", flush=True)
        if buf:
            np.asarray(buf, dtype=np.uint16).tofile(f)
            total += len(buf)
            buf.clear()

    print(f"[DONE] {out_path}: {total:,} tokens ({total / 1e6:.2f}M) in {time.time() - t0:.1f}s", flush=True)


def prepare_fineweb(sp: spm.SentencePieceProcessor, out_dir: str, train_tokens: int, val_tokens: int):
    from datasets import load_dataset
    fw_dir = os.path.join(out_dir, "fw30m_l2")
    print(f"Streaming HuggingFaceFW/fineweb-edu (sample-10BT) -> {fw_dir}", flush=True)
    ds = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
    it = (ex["text"] for ex in ds)

    # Take val first from the deterministic stream head, then train (zero overlap)
    _stream_to_uint16_bin(it, sp, os.path.join(fw_dir, "val_l2.bin"), max_tokens=val_tokens)
    _stream_to_uint16_bin(it, sp, os.path.join(fw_dir, "train_l2.bin"), max_tokens=train_tokens)


def prepare_pg19(sp: spm.SentencePieceProcessor, out_dir: str, train_tokens: int):
    from datasets import load_dataset
    pg_dir = os.path.join(out_dir, "pg19_l2")
    print(f"Streaming emozilla/pg19 -> {pg_dir}", flush=True)

    # Held-out validation + test (all 150 books: 50 validation + 100 test)
    ds_val = load_dataset("emozilla/pg19", split="validation", streaming=True)
    ds_tst = load_dataset("emozilla/pg19", split="test", streaming=True)

    def _val_test_iter():
        for ex in ds_val:
            yield ex["text"]
        for ex in ds_tst:
            yield ex["text"]

    _stream_to_uint16_bin(_val_test_iter(), sp, os.path.join(pg_dir, "val_pg19_l2.bin"), max_tokens=None)

    ds_tr = load_dataset("emozilla/pg19", split="train", streaming=True)
    _stream_to_uint16_bin((ex["text"] for ex in ds_tr), sp, os.path.join(pg_dir, "train_pg19_l2.bin"), max_tokens=train_tokens)


def main():
    ap = argparse.ArgumentParser(description="Prepare Llama-2 32k uint16 datasets for Ledger.")
    ap.add_argument("--dataset", required=True, choices=["fineweb", "pg19", "all"])
    ap.add_argument("--out-dir", default="data", help="Output root directory (default: data)")
    ap.add_argument("--tokenizer", default="data/llama2_tokenizer.model", help="Path to Llama-2 32k tokenizer.model")
    ap.add_argument("--fw-train-tokens", type=int, default=34_533_647, help="FineWeb-Edu train tokens (default: ~34.5M)")
    ap.add_argument("--fw-val-tokens", type=int, default=5_809_342, help="FineWeb-Edu val tokens (default: ~5.8M)")
    ap.add_argument("--pg19-train-tokens", type=int, default=1_312_321_572, help="PG19 train tokens (default: ~1.31B)")
    args = ap.parse_args()

    sp = ensure_tokenizer(args.tokenizer)
    if args.dataset in ("fineweb", "all"):
        prepare_fineweb(sp, args.out_dir, args.fw_train_tokens, args.fw_val_tokens)
    if args.dataset in ("pg19", "all"):
        prepare_pg19(sp, args.out_dir, args.pg19_train_tokens)


if __name__ == "__main__":
    main()
