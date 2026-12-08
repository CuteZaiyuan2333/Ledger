"""语料预处理:文本 → 定长打包流所需的 tokens.bin / doc_offsets.bin / meta.json / partitions_<n_slots>.json。

    python -m pte.data.prepare --src corpus.jsonl --out DIR --tokenizer /path/qwen3 [--field text] [--n_slots 8]

输入为 txt(每行一篇)或 jsonl(每行一个对象,取 --field);分词器为 HF 目录(快速分词器,批量编码)。
分区按文档长度做 LPT 装箱,使各 (卡, 槽) 的词元总数均衡。
"""
from __future__ import annotations

import argparse
import heapq
import json
import os

import numpy as np


def iter_docs(path: str, field: str):
    with open(path, encoding="utf-8", errors="ignore") as f:
        for line in f:
            if path.endswith(".jsonl"):
                r = json.loads(line); txt = r.get(field, "")
            else:
                txt = line.rstrip("\n")
            if txt.strip():
                yield txt


def ingest(src: str, out: str, tokenizer: str, field: str = "text", min_len: int = 2, batch: int = 512) -> dict:
    from transformers import AutoTokenizer
    tk = AutoTokenizer.from_pretrained(tokenizer, use_fast=True)
    os.makedirs(out, exist_ok=True)
    offs, n_tok, n_bytes, n_doc, buf = [0], 0, 0, 0, []

    def flush(ft):
        nonlocal n_tok, n_bytes, n_doc
        if not buf:
            return
        arrs = []
        for txt, ids in zip(buf, tk(buf, add_special_tokens=False)["input_ids"]):
            if len(ids) < min_len:
                continue
            arrs.append(np.asarray(ids, dtype=np.int32)); n_tok += len(ids); n_bytes += len(txt.encode("utf-8"))
            offs.append(n_tok); n_doc += 1
        if arrs:
            np.concatenate(arrs).tofile(ft)
        buf.clear()
    with open(os.path.join(out, "tokens.bin"), "wb") as ft:
        for txt in iter_docs(src, field):
            buf.append(txt)
            if len(buf) >= batch:
                flush(ft)
        flush(ft)
    np.asarray(offs, dtype=np.int64).tofile(os.path.join(out, "doc_offsets.bin"))
    meta = dict(vocab_size=max(tk.vocab_size, len(tk)), tokenizer=tokenizer, n_docs=n_doc, total_tokens=n_tok,
                total_bytes=n_bytes, source=src)
    json.dump(meta, open(os.path.join(out, "meta.json"), "w"), indent=1)
    print("[prepare] %d 篇 %d 词元 → %s" % (n_doc, n_tok, out), flush=True)
    return meta


def partition(out: str, n_parts: int, seed: int = 0) -> None:
    """LPT 装箱:文档按长度降序,依次放进当前最轻的箱;箱内洗牌。"""
    offs = np.fromfile(os.path.join(out, "doc_offsets.bin"), dtype=np.int64)
    lens = np.diff(offs)
    heap = [(0, p) for p in range(n_parts)]; heapq.heapify(heap)
    parts = [[] for _ in range(n_parts)]
    for d in np.argsort(-lens):
        load, p = heapq.heappop(heap); parts[p].append(int(d)); heapq.heappush(heap, (load + int(lens[d]), p))
    rng = np.random.default_rng(seed)
    for p in parts:
        rng.shuffle(p)
    tot = [int(lens[p].sum()) for p in parts]
    json.dump(dict(n_partitions=n_parts, partitions=parts, tokens=tot), open(os.path.join(out, "partitions_%d.json" % n_parts), "w"))
    print("[partition] %d 箱  词元 最少 %d 最多 %d" % (n_parts, min(tot), max(tot)), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True); ap.add_argument("--out", required=True); ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--field", default="text"); ap.add_argument("--n_slots", type=int, default=0, help="分区数 = 卡数 × 每卡槽数")
    a = ap.parse_args()
    ingest(a.src, a.out, a.tokenizer, a.field)
    if a.n_slots:
        partition(a.out, a.n_slots)


if __name__ == "__main__":
    main()
