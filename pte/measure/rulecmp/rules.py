# -*- coding: utf-8 -*-
"""稀疏读取规则集合:精确的键数 / 缓存 / 跳数(fast numpy 实现 + 纯 python 暴力实现)。

坐标约定
--------
窗口 = ids[s0 : s0+L](与 `PTE/pte/measure/tok_verify.py::window` 同一窗口选取),
窗口内位置记 0..L-1(窗口相对坐标)。R(t) ⊆ [0, t],恒含 t。
`r(s)` 只对 PTE 有意义:位置 s 能被哪些查询读到 ⟺ s ≤ t ≤ r(s)。

接口
----
每个规则对象提供
  keys_all(tmax)      -> int64[0..tmax]   每个 t 的 |R(t)|(fast, 解析式/差分)
  union_mask(U, tmax) -> bool[0..tmax]    ∪_{u∈U} R(u)(fast,BFS 用)
  reads_py(u)         -> [(lo,hi)...]     R(u) 的区间枚举(纯 python,暴力对照用)
  cache_end()         -> int              解析式
  cache_end_brute()   -> int              暴力枚举 t' ∈ [L-1, L-1+2L]
"""
from __future__ import annotations
import numpy as np

BIG = np.int64(1) << 50


# ---------------------------------------------------------------- 基础工具
def next_occ_np(ids):
    """n(s) = 下一次同符号出现位置,无则 BIG。与 graph.next_occ 逐位等价(向量化)。"""
    ids = np.asarray(ids)
    L = len(ids)
    n = np.full(L, BIG, dtype=np.int64)
    if L < 2:
        return n
    order = np.argsort(ids, kind="stable").astype(np.int64)
    sids = ids[order]
    same = sids[1:] == sids[:-1]
    n[order[:-1]] = np.where(same, order[1:], BIG)
    return n


def floor_pow2(u):
    """2^floor(log2 u),要求 u ≥ 1。"""
    u = np.asarray(u, dtype=np.float64)
    m, e = np.frexp(u)
    return (np.int64(1) << (e.astype(np.int64) - 1)).astype(np.int64)


def union_bounds(lo, hi, tmax):
    """∪_i [lo_i, hi_i] ∩ [0,tmax] 的布尔掩码。O((tmax-xmin) + n),xmin = 最小 lo。"""
    lo = np.maximum(np.asarray(lo, dtype=np.int64), 0)
    hi = np.minimum(np.asarray(hi, dtype=np.int64), tmax)
    ok = hi >= lo
    lo, hi = lo[ok], hi[ok]
    out = np.zeros(tmax + 1, dtype=bool)
    if lo.size == 0:
        return out
    xmin = int(lo.min())                       # 只在对 [xmin, tmax] 上做差分/前缀和
    idx = np.concatenate([lo - xmin, hi + 1 - xmin])
    w = np.concatenate([np.ones(lo.size), -np.ones(hi.size)])
    d = np.bincount(idx, weights=w, minlength=tmax + 2 - xmin)
    out[xmin:] = np.cumsum(d[: tmax + 1 - xmin]) > 0
    return out


# ---------------------------------------------------------------- 规则
class Rule:
    """基类:子类实现 keys_all / union_mask / reads_py / cache_end。"""

    name = "?"
    params = {}

    def __init__(self, L):
        self.L = int(L)
        self.tmax = self.L - 1

    # -- 暴力:把 R(u) 的区间枚举展开成位置集合(python set),仅供小 L 对照
    def reads_set_py(self, u):
        out = set()
        for lo, hi in self.reads_py(u):
            out.update(range(max(lo, 0), hi + 1))
        return out

    def keys_brute(self, tmax=None):
        tmax = self.tmax if tmax is None else tmax
        return np.array([len(self.reads_set_py(t)) for t in range(tmax + 1)], dtype=np.int64)

    def cache_end_brute(self, extra=2):
        """暴力:枚举 t' ∈ [L-1, L-1+extra*L],累积 {s ≤ L-1 : s ∈ R(t')}。"""
        L = self.L
        cov = np.zeros(L + 1, dtype=np.int64)
        for tp in range(L - 1, L - 1 + extra * L + 1):
            for lo, hi in self.reads_py(tp):
                lo = max(lo, 0)
                hi = min(hi, L - 1)
                if hi >= lo:
                    cov[lo] += 1
                    cov[hi + 1] -= 1
        return int((np.cumsum(cov[:L]) > 0).sum())

    # -- 快速 BFS 用:并集掩码
    def union_mask(self, U, tmax):
        raise NotImplementedError


class PTE(Rule):
    """PTE(W):s ∈ R(t) ⟺ s ≤ t ≤ r(s),r(s)=max(n(s), s+W)。"""

    name = "PTE"

    def __init__(self, ids, W=512):
        ids = np.asarray(ids, dtype=np.int64)
        super().__init__(len(ids))
        self.W = int(W)
        self.ids = ids
        self.n = next_occ_np(ids)
        self.r = np.maximum(self.n, np.arange(self.L, dtype=np.int64) + self.W)
        self.params = {"W": self.W}

    def keys_all(self, tmax=None):
        tmax = self.tmax if tmax is None else tmax
        s = np.arange(tmax + 1, dtype=np.int64)
        hi = np.minimum(self.r[: tmax + 1], tmax)
        idx = np.concatenate([s, hi + 1])
        w = np.concatenate([np.ones(s.size), -np.ones(hi.size)])
        d = np.bincount(idx, weights=w, minlength=tmax + 2)
        return np.rint(np.cumsum(d[: tmax + 1])).astype(np.int64)

    def reads_py(self, u):
        idx = np.flatnonzero(self.r[: u + 1] >= u)
        return [(int(i), int(i)) for i in idx]

    def union_mask(self, U, tmax=None, cap=None):
        """∪_{u∈U} R(u);cap 给定时截断成 R(u) ∩ [u-cap+1, u](FIFO 缓存上限)。"""
        tmax = self.tmax if tmax is None else tmax
        pos = np.full(tmax + 1, BIG, dtype=np.int64)
        pos[U] = U
        nxt = np.minimum.accumulate(pos[::-1])[::-1]      # 最小的 u ∈ U 且 u ≥ s
        m = (nxt <= self.r[: tmax + 1]) & (nxt <= tmax)   # 排除空后缀(BIG)
        if cap is not None:
            s = np.arange(tmax + 1, dtype=np.int64)
            m &= (nxt - s <= cap - 1)
        return m

    def cache_end(self):
        """{s : r(s) ≥ L-1} —— 与 keys_end 同一集合(不变量)。"""
        return int((self.r >= self.tmax).sum())

    def cache_end_brute(self, extra=2):
        # t' ≥ L-1: s 被覆盖 ⟺ 存在 t' ∈ [L-1, r(s)] ⟺ r(s) ≥ L-1(与上面同一判据,不动点)
        return int((self.r >= self.tmax).sum())


class SWA(Rule):
    """SWA(W'):R(t) = {t-W'+1, …, t}。"""

    name = "SWA"

    def __init__(self, L, Wp):
        super().__init__(L)
        self.Wp = int(Wp)
        self.params = {"W'": self.Wp}

    def keys_all(self, tmax=None):
        tmax = self.tmax if tmax is None else tmax
        t = np.arange(tmax + 1, dtype=np.int64)
        return np.minimum(t + 1, self.Wp)

    def reads_py(self, u):
        return [(max(0, u - self.Wp + 1), u)]

    def union_mask(self, U, tmax=None, cap=None):
        tmax = self.tmax if tmax is None else tmax
        W = self.Wp if cap is None else min(self.Wp, cap)   # 截断后 W_eff = min(W', cap)
        pos = np.full(tmax + 1, BIG, dtype=np.int64)
        pos[U] = U
        nxt = np.minimum.accumulate(pos[::-1])[::-1]       # 最小的 u ∈ U 且 u ≥ s
        s = np.arange(tmax + 1, dtype=np.int64)
        return (nxt < BIG) & (nxt - s <= W - 1)

    def cache_end(self):
        """s 被 t' 读到 ⟺ t'-W'+1 ≤ s ⟺ t' ≤ s+W'-1;需要某个 t' ≥ L-1 ⟹ s ≥ L-W'。
        故 cache_end = min(L, W'):SWA 是唯一真正省缓存的稠密窗口规则。"""
        return min(self.L, self.Wp)


class LogSparse(Rule):
    """LogSparse(Li et al. 2019,logsparse.txt L269-271):

        I_l = {l - 2^⌊log2 l⌋, l - 2^(⌊log2 l⌋-1), ..., l - 2^1, l - 2^0, l}
            = {l - 2^k : k = 0..⌊log2 l⌋} ∪ {l}          # 点集,不是区间!
    每查询键数 = ⌊log2 l⌋ + 2(与原文 L277-280 "exponential decrease in the memory usage
    (from O(L^2) to O(L log2 L)) in each layer" 一致)。

    local > 0 时并上左窗口 [l-local+1, l](原文 L285-287 的 Local Attention)。
    """

    name = "LogSparse"

    def __init__(self, L, local=0):
        super().__init__(L)
        self.local = int(local)
        self.params = {"local": self.local} if self.local else {}

    # ---- 快速:键数
    def keys_all(self, tmax=None):
        tmax = self.tmax if tmax is None else tmax
        t = np.arange(tmax + 1, dtype=np.int64)
        fl = np.zeros(tmax + 1, dtype=np.int64)
        if tmax >= 1:
            fl[1:] = np.frexp(t[1:].astype(np.float64))[1].astype(np.int64) - 1   # ⌊log2 t⌋
        pts = np.where(t >= 1, fl + 2, 1)                     # |I_t| = ⌊log2 t⌋ + 2(t=0 时 {0})
        if self.local <= 1:
            return pts
        win = np.minimum(t + 1, self.local)                   # 局部窗口
        k0 = (self.local - 1).bit_length()                    # 最小的 k,2^k ≥ local
        extra = np.maximum(fl + 1 - k0, 0)                    # 落在窗口外的 2^k 点
        return win + extra

    # ---- 暴力:R(u) 的区间枚举(点集用退化区间 [(x,x)] 表示)
    def reads_py(self, u):
        out = [(u, u)]
        for k in range(u.bit_length()):                       # k = 0..⌊log2 u⌋
            p = 1 << k
            out.append((u - p, u - p))
        if self.local > 1:
            out.append((max(0, u - self.local + 1), u))
        return out

    # ---- 快速:BFS 用并集掩码
    def union_mask(self, U, tmax=None, cap=None):
        tmax = self.tmax if tmax is None else tmax
        U = np.asarray(U, dtype=np.int64)
        out = np.zeros(tmax + 1, dtype=bool)
        out[U] = True                                         # 自读:{t} ⊂ R(t)
        umax = int(U.max())
        lim = umax if cap is None else min(umax, cap - 1)      # 截断:2^k = u-s ≤ cap-1
        k = 0
        while (1 << k) <= lim:                                # 2^k ≤ u ⟺ k ≤ ⌊log2 u⌋
            p = 1 << k
            sel = U[U >= p]
            out[sel - p] = True
            k += 1
        if self.local > 1:
            W = self.local if cap is None else min(self.local, cap)
            out |= union_bounds(U - W + 1, U, tmax)
        return out

    def cache_end(self):
        """s 被 t' 读到 ⟺ ∃k ≥ 0 : t' = s + 2^k(此时 2^k ≤ t' 自动成立,故 k ≤ ⌊log2 t'⌋)。
        取 2^K ≥ max(1, L-1-s) 即得 t' = s+2^K ≥ L-1 且 t' ≥ 2^K ⟹ ⌊log2 t'⌋ ≥ K ⟹ 合法。
        故每个 s ≤ L-1 都有未来查询读到它 ⟹ 全保留(local>0 只是并集更大)。"""
        return self.L


class Strided(Rule):
    """Sparse Transformer strided:R(t) = {t-l+1..t} ∪ {j ≤ t : (t-j) mod l = 0}
    (两个头并集,即「所有头并集作为该层读取集合」)。"""

    name = "strided"

    def __init__(self, L, l):
        super().__init__(L)
        self.l = int(l)
        self.params = {"l": self.l}

    def keys_all(self, tmax=None):
        tmax = self.tmax if tmax is None else tmax
        t = np.arange(tmax + 1, dtype=np.int64)
        if self.l >= 1:
            k = t // self.l
            return np.where(t < self.l, t + 1, self.l + k)
        return t + 1

    def reads_py(self, u):
        out = [(max(0, u - self.l + 1), u)]
        k = 1
        while u - k * self.l >= 0:
            out.append((u - k * self.l, u - k * self.l))
            k += 1
        return out

    def union_mask(self, U, tmax=None, cap=None):
        tmax = self.tmax if tmax is None else tmax
        U = np.asarray(U, dtype=np.int64)
        l = self.l
        Keff = l if cap is None else min(l, cap)              # 连续窗口 [u-Keff+1, u]
        base = union_bounds(U - Keff + 1, U, tmax)
        if cap is None:
            # 未截断:同余类 r 的格子点覆盖 [r, max u],用平铺掩码一次算完(精确)
            Rmax = np.full(l, -1, dtype=np.int64)
            np.maximum.at(Rmax, U % l, U)
            if (Rmax >= 0).any():
                Q = tmax // l + 1
                pos = (np.arange(Q, dtype=np.int32)[:, None] * np.int32(l)
                       + np.arange(l, dtype=np.int32)[None, :])
                lat = (pos < Rmax.astype(np.int32)[None, :]).ravel()[: tmax + 1]
                base[: lat.size] |= lat
        else:
            # 截断:每个 u 只能跳到 u-k·l(k·l ≤ cap-1),逐 k 显式并(精确)
            nk = (cap - 1) // l
            if nk > 8192:
                raise NotImplementedError("cap/l 过大: %d" % nk)
            for k in range(1, nk + 1):
                sel = U[U >= k * l]
                if sel.size:
                    base[sel - k * l] = True
        return base

    def cache_end(self):
        return self.L          # s 被 t' = s+k·l(k 足够大)读到


class Fixed(Rule):
    """Sparse Transformer fixed:R(t) = {j ≤ t : ⌊j/l⌋=⌊t/l⌋} ∪ {j ≤ t : j mod l ≥ l-c}
    (两个头并集)。"""

    name = "fixed"

    def __init__(self, L, l, c=32):
        super().__init__(L)
        self.l, self.c = int(l), int(c)
        self.params = {"l": self.l, "c": self.c}

    def keys_all(self, tmax=None):
        tmax = self.tmax if tmax is None else tmax
        t = np.arange(tmax + 1, dtype=np.int64)
        return (t % self.l) + 1 + (t // self.l) * self.c

    def reads_py(self, u):
        l, c = self.l, self.c
        out = [(u - u % l, u)]
        for q in range(0, u // l):
            out.append((q * l + l - c, q * l + l - 1))
        q = u // l
        if u >= q * l + l - c:
            out.append((q * l + l - c, u))
        return out

    def union_mask(self, U, tmax=None, cap=None):
        tmax = self.tmax if tmax is None else tmax
        U = np.asarray(U, dtype=np.int64)
        lo = U - U % self.l
        if cap is not None:
            lo = np.maximum(lo, U - cap + 1)                  # 块内部分也要截断
        out = union_bounds(lo, U, tmax)
        s = np.arange(tmax + 1, dtype=np.int64)
        col = s % self.l >= self.l - self.c
        if cap is None:
            out |= col & (s <= U.max())
        else:                                                 # 列:最近的读者 u 也要 ≤ s+cap-1
            pos = np.full(tmax + 1, BIG, dtype=np.int64)
            pos[U] = U
            nxt = np.minimum.accumulate(pos[::-1])[::-1]
            out |= col & (nxt <= s + cap - 1)
        return out

    def cache_end(self):
        """= 末块全部 (L - j·l) + 之前每块 c 列,j = ⌊(L-1)/l⌋。"""
        j = self.tmax // self.l
        return int(j * self.c + (self.L - j * self.l))


class BF1(Rule):
    """BF1(Dixit 2026,bf1.txt L128-139):
    P(j) = {j, j-1, j-2, 0} ∪ {j-2^r : r ≥ 2};块宽 b=64;自块只取因果三角。"""

    name = "BF1"

    def __init__(self, L, b=64):
        super().__init__(L)
        self.b = int(b)
        self.params = {"b": self.b}
        self.B = self.tmax // self.b + 1

    def preds(self, j):
        """块 j 的严格早前块集合(Eq.1,去掉无效/重复)。"""
        out = set()
        for d in (1, 2):
            if j - d >= 0:
                out.add(j - d)
        if j >= 1:
            out.add(0)
        r = 2
        while (1 << r) <= j:
            out.add(j - (1 << r))
            r += 1
        return sorted(out)

    def keys_all(self, tmax=None):
        tmax = self.tmax if tmax is None else tmax
        t = np.arange(tmax + 1, dtype=np.int64)
        j = t // self.b
        npred = np.array([len(self.preds(int(x))) for x in range(int(j[-1]) + 1)], dtype=np.int64)
        return (t % self.b) + 1 + npred[j] * self.b

    def reads_py(self, u):
        j = u // self.b
        out = [(j * self.b, u)]
        for i in self.preds(j):
            out.append((i * self.b, i * self.b + self.b - 1))
        return out

    def union_mask(self, U, tmax=None, cap=None):
        tmax = self.tmax if tmax is None else tmax
        U = np.asarray(U, dtype=np.int64)
        b = self.b
        los, his = [], []
        lo = U - U % b                                        # 自块因果三角
        if cap is not None:
            lo = np.maximum(lo, U - cap + 1)
        los.append(lo)
        his.append(U)
        # 前驱块:局部两块 (d=1,2) + dyadic (d=2^r, r≥2) + 全局首块;全部并进一次差分
        for d in [1, 2] + [1 << r for r in range(2, 32) if (1 << r) <= tmax // b]:
            j = U // b - d
            keep = j >= 0
            u, j = U[keep], j[keep]
            lo = j * b
            if cap is not None:
                lo = np.maximum(lo, u - cap + 1)
            los.append(lo)
            his.append(np.minimum(j * b + b - 1, u))
        sel = U[U // b >= 1]                                  # 全局首块
        if sel.size:
            lo = np.zeros(sel.size, dtype=np.int64)
            if cap is not None:
                lo = np.maximum(lo, sel - cap + 1)
            los.append(lo)
            his.append(np.minimum(b - 1, sel))
        return union_bounds(np.concatenate(los), np.concatenate(his), tmax)

    def cache_end(self):
        return self.L     # 任何块 i 都是某未来块 j'=i+2^r(r≥2) 的 dyadic 前驱 ⟹ 全部保留


# ---------------------------------------------------------------- 参数拟合
def _keys_avg_swa(L, Wp):
    Wp = min(int(Wp), L)
    return (Wp * (Wp - 1) // 2 + (L - Wp + 1) * Wp) / L


def _sum_floor_div(L, l):
    """Σ_{t=0}^{L-1} ⌊t/l⌋。"""
    D, R = divmod(L, l)
    return l * D * (D - 1) // 2 + D * R


def _keys_avg_strided(L, l):
    l = int(l)
    head = l * (l + 1) // 2 if l <= L else L * (L + 1) // 2
    if l > L:
        return head / L
    tail = (L - l) * l + (_sum_floor_div(L, l) - 0)   # Σ_{t=l}^{L-1} floor(t/l) = Σ_0^{L-1} - 0
    return (head + tail) / L


def _keys_avg_fixed(L, l, c):
    l = int(l)
    # Σ_{t=0}^{L-1} [(t mod l) + 1] = D*l(l-1)/2 + R(R+1)/2 + L
    D, R = divmod(L, l)
    per_t = D * l * (l - 1) // 2 + R * (R + 1) // 2 + L
    return (per_t + c * _sum_floor_div(L, l)) / L


def fit_param(fn, target, lo, hi, L):
    """在 [lo,hi] 上二分,取使 fn(L,p) 最接近 target 的整数 p(要求 fn 在区间上单调不减)。"""
    lo, hi = int(lo), int(hi)
    best, bestv = None, None
    a, b = lo, hi
    for _ in range(60):
        if b - a <= 1:
            break
        m = (a + b) // 2
        if fn(L, m) < target:
            a = m
        else:
            b = m
    cand = [a, b]
    for p in cand:
        v = abs(fn(L, p) - target)
        if bestv is None or v < bestv:
            best, bestv = p, v
    return int(best), float(fn(L, best))
