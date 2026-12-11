"""定长打包流(预训练)。

目录格式(prepare.py 产出):tokens.bin(int32,全部文档首尾相接)、doc_offsets.bin(int64,n_doc+1)、
meta.json、partitions_<n_slots>.json(每个 (卡, 槽) 分到的文档号列表)。
每个槽顺序读取自己的文档,窗口长 L+1(末位只作目标);文档在窗口内结束时下一篇紧接其后,
文档跨窗口时下一窗口从本窗口末位重新开始(该位在两个窗口里都是输入)。
"""
from __future__ import annotations

import json
import os
import random

import numpy as np
import torch


class PackedStream:
    def __init__(self, data_dir: str, seq_len: int, n_slots: int, rank: int = 0, world: int = 1,
                 seed: int = 0, device=None):
        if device is None:
            from .. import _accel
            device = _accel.DEV
        self.L, self.B, self.dev = seq_len, n_slots, device
        self.tok = np.memmap(os.path.join(data_dir, "tokens.bin"), dtype=np.int32, mode="r")
        self.off = np.fromfile(os.path.join(data_dir, "doc_offsets.bin"), dtype=np.int64)
        self.meta = json.load(open(os.path.join(data_dir, "meta.json")))
        pp = os.path.join(data_dir, "partitions_%d.json" % n_slots)
        if os.path.exists(pp):
            parts = json.load(open(pp))["partitions"]
            assert len(parts) >= (rank + 1) * n_slots, "分区数 %d 不够 rank %d × %d 槽" % (len(parts), rank, n_slots)
            self.docs = [list(parts[rank * n_slots + s]) for s in range(n_slots)]
        else:                                                   # 无分区文件:按文档号轮转切分
            nd = len(self.off) - 1
            self.docs = [list(range(rank * n_slots + s, nd, world * n_slots)) for s in range(n_slots)]
        self.rng = [random.Random(seed * 1000 + rank * 97 + s) for s in range(n_slots)]
        for s in range(n_slots):
            self.rng[s].shuffle(self.docs[s])
        self.ptr = [0] * n_slots          # 下一篇文档在 docs[s] 里的下标
        self.cur = [-1] * n_slots         # 当前文档号
        self.pos = [0] * n_slots          # 当前文档内的读取位置
        self.epoch = [0] * n_slots
        self.n_seen = 0

    @property
    def total_tokens(self) -> int:
        return int(self.meta.get("total_tokens", len(self.tok)))

    def _next_doc(self, s: int) -> int:
        if self.ptr[s] >= len(self.docs[s]):
            self.epoch[s] += 1
            self.rng[s].shuffle(self.docs[s])
            self.ptr[s] = 0
        d = self.docs[s][self.ptr[s]]
        self.ptr[s] += 1
        return d

    def _fill(self, s: int, N: int):
        out = np.zeros(N, dtype=np.int64); doc = np.full(N, -1, dtype=np.int64); f = 0
        while f < N:
            if self.cur[s] < 0:
                self.cur[s] = self._next_doc(s); self.pos[s] = 0
            d = self.cur[s]; a, b = int(self.off[d]), int(self.off[d + 1])
            take = min(b - a - self.pos[s], N - f)
            out[f:f + take] = self.tok[a + self.pos[s]:a + self.pos[s] + take]
            doc[f:f + take] = d
            f += take; self.pos[s] += take
            if self.pos[s] >= b - a:
                self.cur[s] = -1
            elif f == N:
                self.pos[s] -= 1                                # 末位只是目标,下一窗口从它重新开始
        return out, doc

    def next(self):
        """→ (tokens [B, L+1], doc_ids [B, L+1], loss_mask [B, L], n_types)。"""
        N = self.L + 1
        toks = np.zeros((self.B, N), dtype=np.int64); docs = np.zeros((self.B, N), dtype=np.int64)
        for s in range(self.B):
            toks[s], docs[s] = self._fill(s, N)
        n_types = max(len(np.unique(toks[s, :self.L])) for s in range(self.B))
        self.n_seen += self.B * self.L
        return (torch.from_numpy(toks).to(self.dev), torch.from_numpy(docs).to(self.dev),
                torch.from_numpy(docs[:, :self.L] >= 0).to(self.dev), n_types)

    def state(self) -> dict:
        return dict(ptr=self.ptr, cur=self.cur, pos=self.pos, epoch=self.epoch, n_seen=self.n_seen,
                    rng=[r.getstate() for r in self.rng], docs=self.docs)

    def load_state(self, st: dict) -> None:
        self.ptr, self.cur, self.pos, self.epoch, self.n_seen = st["ptr"], st["cur"], st["pos"], st["epoch"], st["n_seen"]
        self.docs = st["docs"]
        for r, x in zip(self.rng, st["rng"]):
            r.setstate(x)
