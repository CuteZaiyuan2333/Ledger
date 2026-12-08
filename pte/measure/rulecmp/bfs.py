# -*- coding: utf-8 -*-
"""跳跃数:快速(掩码层推进)BFS 与暴力(显式邻接表)BFS,及统计口径。"""
from __future__ import annotations
import numpy as np


def hops_fast(rule, t=None, kmax=64, allowed=None, cap=None):
    """从查询 t 沿读取边回溯 BFS,返回 hop[0..t](0 = s==t, -1 = kmax 内不可达)。

    每层做一次 O(t) 的并集掩码;层数 ≤ kmax(与 tok_verify 的 KMAX=64 同口径)。
    cap: 每个查询的读取集合截断为 R(u) ∩ [u-cap+1, u](FIFO 缓存上限,None = 不截断)。
    allowed: 位置掩码(None = 全部);用于"从末位一次性砍缓存"的旧口径,现在只作调试保留。
    """
    t = rule.tmax if t is None else int(t)
    hop = np.full(t + 1, -1, dtype=np.int16)
    hop[t] = 0
    F = np.zeros(t + 1, dtype=bool)
    F[t] = True
    vis = F.copy()
    if allowed is not None:
        vis &= allowed[: t + 1]
        F &= allowed[: t + 1]
        hop[t] = 0 if allowed[t] else -1
        if not F[t]:
            F[:] = False
    k = 0
    while k < kmax and F.any():
        if vis.all():
            break
        U = np.flatnonzero(F)
        C = rule.union_mask(U, t, cap=cap)
        if allowed is not None:
            C &= allowed[: t + 1]
        new = C & ~vis
        if not new.any():
            break
        k += 1
        hop[new] = k
        vis |= new
        F = new
    return hop


def hops_brute(rule, t=None, kmax=64, cap=None):
    """显式邻接表(每个 u 的 R(u) 用 python 集合列出)+ 朴素 BFS。仅用于小 L 对照。
    cap 给定时邻接表为 R(u) ∩ [u-cap+1, u]。"""
    t = rule.tmax if t is None else int(t)
    adj = [tuple(sorted(s for s in rule.reads_set_py(u) if cap is None or s >= u - cap + 1))
           for u in range(t + 1)]
    hop = np.full(t + 1, -1, dtype=np.int64)
    hop[t] = 0
    frontier = [t]
    k = 0
    while frontier and k < kmax:
        k += 1
        nxt = []
        for u in frontier:
            for s in adj[u]:
                if hop[s] < 0:
                    hop[s] = k
                    nxt.append(s)
        frontier = nxt
    return hop


def hop_stats(hop, L, kmax=64):
    """统计口径与 tok_verify.window 一致:far = 距离 > L//2 的来源。"""
    t = L - 1
    far = hop[: t - L // 2].astype(np.int64)
    hist = hop[: t + 1].astype(np.int64)
    n = far.size
    reach = far[far > 0]
    d = dict(
        far_n=int(n),
        far_mean=float(reach.mean()) if reach.size else None,
        far_max=int(far.max()) if n else None,
        far_le2=float(((far >= 1) & (far <= 2)).mean()) if n else None,
        far_le3=float(((far >= 1) & (far <= 3)).mean()) if n else None,
        far_gt2=float((far > 2).mean()) if n else None,
        far_gt3=float((far > 3).mean()) if n else None,
        far_gt12=float((far > 12).mean()) if n else None,
        far_unreach=float((far < 0).mean()) if n else None,
        all_le3=float(((hist >= 1) & (hist <= 3)).sum() / (t + 1)),
        all_unreach=float((hist < 0).sum() / (t + 1)),
        max_hop=int(hist.max()),
    )
    return d
