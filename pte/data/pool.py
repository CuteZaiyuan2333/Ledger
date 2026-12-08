"""强化训练题池:npz(flat 词元、lens、golds),每题 = (提示词元, 参考答案)。"""
from __future__ import annotations

import numpy as np


def load_pool(path: str):
    z = np.load(path, allow_pickle=True)
    flat, lens, golds = z["flat"], z["lens"], z["golds"]
    off = np.concatenate([[0], np.cumsum(lens)])
    return [(flat[off[i]:off[i + 1]].tolist(), str(golds[i])) for i in range(len(lens))]


def save_pool(path: str, prompts, golds) -> None:
    lens = np.array([len(p) for p in prompts], dtype=np.int32)
    flat = np.concatenate([np.asarray(p, dtype=np.int32) for p in prompts]) if prompts else np.zeros(0, np.int32)
    np.savez(path, flat=flat, lens=lens, golds=np.array(list(golds), dtype=object), allow_pickle=True)


def build_from_qa(qa_path: str, corpus: str, tokenizer: str, out: str, battery: str | None = None) -> None:
    """电池同构问答 jsonl(doc/anchor/alen/q/kind)→ 强化训练题池;battery 给出时按 doc 剔除其文档。"""
    import json
    from transformers import AutoTokenizer
    from ..eval.qa import build_items
    tk = AutoTokenizer.from_pretrained(tokenizer)
    if battery:
        bad = {json.loads(l)["doc"] for l in open(battery, encoding="utf-8")}
        rows = [l for l in open(qa_path, encoding="utf-8") if json.loads(l)["doc"] not in bad]
        qa_path = qa_path + ".nobat"
        open(qa_path, "w", encoding="utf-8").writelines(rows)
    items = build_items(qa_path, corpus, tk)
    save_pool(out, [ids for ids, _, _ in items], [g for _, g, _ in items])
    print("[pool] %s  %d 题" % (out, len(items)), flush=True)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--qa", required=True); ap.add_argument("--corpus", required=True)
    ap.add_argument("--tokenizer", required=True); ap.add_argument("--out", required=True); ap.add_argument("--battery", default=None)
    a = ap.parse_args()
    build_from_qa(a.qa, a.corpus, a.tokenizer, a.out, a.battery)
