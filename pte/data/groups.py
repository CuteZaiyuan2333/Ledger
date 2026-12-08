"""前缀共享分组(监督训练数据)。jsonl 每行一组:
    {"p": [前缀词元(材料+模板)], "b": [[分支词元:问句+答案+结束符], ...], "s": [各分支监督起点]}
分支 j 的位置 ≥ s[j] 受监督(答案与结束符)。"""
from __future__ import annotations

import json
import random


def iter_groups(path: str, rank: int = 0, world: int = 1, start: int = 0, epochs: int = 1):
    """按 rank 跨步取组;第 2 遍起按遍号重洗牌;每遍截到 world 的整数倍使各 rank 组数相等。"""
    offs = []
    with open(path, "rb") as f:
        off = 0
        for line in f:
            offs.append(off); off += len(line)
    n = len(offs) // world * world
    k = 0
    with open(path, "rb") as f:
        for ep in range(epochs):
            order = list(range(n))
            if ep:
                random.Random(ep).shuffle(order)
            for i in order[rank::world]:
                k += 1
                if k <= start:
                    continue
                f.seek(offs[i]); r = json.loads(f.readline())
                yield k, r["p"], r["b"], r["s"]
