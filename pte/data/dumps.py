"""教师采样产物(dump 目录)读取:ids.npy [N, L] int32、meta.jsonl(每行 i/plen/n/npos/cap …)、index.json。"""
from __future__ import annotations

import json
import os

import numpy as np


def read_dump(path: str):
    """→ (ids memmap, metas list, index dict|None)。"""
    ids = np.load(os.path.join(path, "ids.npy"), mmap_mode="r")
    metas = [json.loads(l) for l in open(os.path.join(path, "meta.jsonl"), encoding="utf-8")]
    ip = os.path.join(path, "index.json")
    index = json.load(open(ip)) if os.path.exists(ip) else None
    return ids, metas, index


def token_counts(paths: list[str]) -> dict:
    """各 dump 的输入词元数与答案(监督)词元数。"""
    out = {}
    for p in paths:
        _, metas, _ = read_dump(p)
        out[p] = dict(rows=len(metas), input=int(sum(m["n"] for m in metas)),
                      answer=int(sum(m["n"] - m["plen"] for m in metas)))
    return out
