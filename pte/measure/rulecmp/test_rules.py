# -*- coding: utf-8 -*-
"""暴力对照测试:pytest -q test_rules.py

覆盖
 1. 每个规则的 union_mask 与「显式区间枚举出来的 R(u)」逐位置一致(小 L 全量,大 L 抽样);
 2. 显式邻接表暴力 BFS vs 快速 BFS,逐来源(所有位置)比跳数;
 3. 键数/缓存:解析式 vs 暴力枚举(t' 枚举到 L-1+2L);
 4. SWA 跳数 = ⌈d/(W'-1)⌉(精确),并记录与 ⌈d/W'⌉ 的差异;
 5. LogSparse 跳数 ≤ ⌊log2 L⌋+1;
 6. PTE cache_end == keys_end(不变量);
 7. 快速 BFS 与参考实现 pte.measure.graph.hops_at 在 PTE 上逐位置一致。
"""
from __future__ import annotations
import os
import sys
import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rules import (PTE, SWA, LogSparse, Strided, Fixed, BF1)      # noqa: E402
from bfs import hops_fast, hops_brute                            # noqa: E402

L2048 = 2048


def make_rules(ids, L):
    return [
        PTE(ids, 512), PTE(ids, 8),
        SWA(L, 64), SWA(L, 512), SWA(L, 3),
        LogSparse(L), LogSparse(L, local=512),
        Strided(L, 16), Strided(L, 2048), Strided(L, 3),
        Fixed(L, 64, 8), Fixed(L, 512, 32),
        BF1(L, 64), BF1(L, 8),
    ]


@pytest.mark.parametrize("V", [4, 64, 2048])
def test_union_mask_matches_bruteforce(V):
    """union_mask 单点前沿必须等于 reads_py 枚举出的集合。"""
    rng = np.random.default_rng(V)
    ids = rng.integers(0, V, L2048, dtype=np.int32)
    L = 512
    sub = ids[:L]
    for rule in make_rules(sub, L):
        for u in list(range(L)):
            got = rule.union_mask(np.array([u], dtype=np.int64), L - 1)
            want = np.zeros(L, dtype=bool)
            for s in rule.reads_set_py(u):
                if s < L:
                    want[s] = True
            assert got.shape == want.shape
            assert np.array_equal(got, want), "%s u=%d" % (rule.name, u)


@pytest.mark.parametrize("V", [4, 64, 2048])
def test_keys_fast_vs_brute(V):
    rng = np.random.default_rng(1000 + V)
    ids = rng.integers(0, V, L2048, dtype=np.int32)
    # 全量逐 t:L=512
    short = ids[:512]
    for rule in make_rules(short, 512):
        assert np.array_equal(rule.keys_all(511), rule.keys_brute(511)), rule.name
    # L=2048:抽样 t(集合枚举 O(t),逐 t 全量太慢)
    for rule in make_rules(ids, L2048):
        ts = list(range(0, 8)) + list(range(0, L2048, 64)) + [L2048 - 1]
        fast = rule.keys_all(L2048 - 1)
        for t in ts:
            assert int(fast[t]) == len(rule.reads_set_py(t)), "%s t=%d" % (rule.name, t)


@pytest.mark.parametrize("V", [4, 64, 2048])
def test_hops_fast_vs_brute(V):
    rng = np.random.default_rng(2000 + V)
    ids = rng.integers(0, V, L2048, dtype=np.int32)
    for rule in make_rules(ids, L2048):
        for t in [L2048 - 1, L2048 - 124, 255]:
            hb = hops_brute(rule, t)
            hf = hops_fast(rule, t).astype(np.int64)
            assert np.array_equal(hb, hf), "%s t=%d 首个差异 %s" % (
                rule.name, t, np.flatnonzero(hb != hf)[:5])


def test_hops_brute_all_positions_small():
    """小 L 上「逐位置」比得更狠:每个位置都当查询。"""
    rng = np.random.default_rng(7)
    L = 128
    ids = rng.integers(0, 12, L, dtype=np.int32)
    for rule in make_rules(ids, L):
        for t in range(L):
            assert np.array_equal(hops_brute(rule, t), hops_fast(rule, t).astype(np.int64)), \
                "%s t=%d" % (rule.name, t)


@pytest.mark.parametrize("L,V", [(64, 16), (100, 16), (256, 16), (1000, 16),
                                  (2048, 4), (2048, 64), (2048, 2048)])
def test_cache_analytic_vs_brute(L, V):
    rng = np.random.default_rng(3000 + L + V)
    ids = rng.integers(0, V, L, dtype=np.int32)
    for rule in make_rules(ids, L):
        assert int(rule.cache_end()) == int(rule.cache_end_brute()), \
            "%s L=%d V=%d 解析 %d vs 暴力 %d" % (rule.name, L, V, rule.cache_end(), rule.cache_end_brute())


def test_swa_hop_formula():
    """SWA 精确跳数 = ⌈d/(W'-1)⌉(d = t-s);⌈d/W'⌉ 只在 W'=到达半径口径下成立。"""
    rng = np.random.default_rng(11)
    L, t = 4096, 4095
    ids = rng.integers(0, 8, L, dtype=np.int32)
    for Wp in [2, 3, 17, 512, 1024]:
        rule = SWA(L, Wp)
        hop = hops_fast(rule, t, kmax=t + 1).astype(np.int64)
        d = t - np.arange(t + 1)
        want = np.ceil(d / (Wp - 1)).astype(np.int64)
        assert np.array_equal(hop, want), "W'=%d" % Wp
    rule = SWA(L, 512)
    d = t - np.arange(t + 1)
    n_diff = int((np.ceil(d / 512) != np.ceil(d / 511)).sum())
    print("⌈d/W'⌉ 与 ⌈d/(W'-1)⌉ 在 W'=512, L=4096 上不同的位置数 =", n_diff)
    assert n_diff > 0          # 明确:两者不等,REPORT 里写明用的是到达半径口径


def test_logsparse_hop_bound():
    rng = np.random.default_rng(12)
    for L in [256, 1024, 4096, 16384]:
        ids = rng.integers(0, 32, L, dtype=np.int32)
        for rule in [LogSparse(L), LogSparse(L, local=128)]:
            hop = hops_fast(rule, L - 1).astype(np.int64)
            bound = int(np.floor(np.log2(L))) + 1
            assert hop.max() <= bound, "L=%d max=%d bound=%d" % (L, hop.max(), bound)


def test_pte_cache_equals_keys():
    rng = np.random.default_rng(13)
    for L in [128, 1000, 4096]:
        for V in [2, 8, 4096]:
            ids = rng.integers(0, V, L, dtype=np.int32)
            for W in [1, 4, 512]:
                rule = PTE(ids, W)
                assert rule.cache_end() == int(rule.keys_all()[L - 1]), \
                    "L=%d V=%d W=%d" % (L, V, W)


def test_pte_fast_bfs_matches_reference():
    """与 PTE 仓库 graph.hops_at 逐位置对拍(参考实现用不同算法)。"""
    sys.path.insert(0, os.path.expanduser("~/Study/MRF/MathBrain-release/PTE"))
    from pte.measure.graph import r_of, hops_at
    rng = np.random.default_rng(14)
    for L in [256, 1024, 4096]:
        for V in [4, 64, 2048]:
            ids = rng.integers(0, V, L, dtype=np.int32)
            for W in [1, 8, 512]:
                seq = ids.astype(np.int64)
                rule = PTE(seq, W)
                assert np.array_equal(rule.r, r_of(seq, W))
                ref = hops_at(r_of(seq, W), L - 1, kmax=64).astype(np.int64)
                got = hops_fast(rule, L - 1).astype(np.int64)
                assert np.array_equal(ref, got), "L=%d V=%d W=%d" % (L, V, W)


# ============================================================ #
# 独立于实现的「规格测试」                                      #
# 期望集合全部由原文公式出发、用最朴素的 python 从零写一遍,        #
# 不 import 被测实现里的任何定义函数。                           #
# ============================================================ #
BIGP = 1 << 50


def spec_pte_reads(ids, W, t):
    """原文/代码:r(s) = max(n(s), s+W),s ∈ R(t) ⟺ s ≤ t ≤ r(s)。"""
    out = []
    for s in range(t + 1):
        nxt = BIGP
        for u in range(s + 1, len(ids)):
            if ids[u] == ids[s]:
                nxt = u
                break
        if max(nxt, s + W) >= t:
            out.append(s)
    return set(out)


def spec_swa(t, Wp):
    return set(range(max(0, t - Wp + 1), t + 1))


def spec_logsparse(t, local=0):
    """logsparse.txt L269-271(把 PDF 压平的上标还原):
    I_l = {l - 2^⌊log2 l⌋, l - 2^(⌊log2 l⌋-1), ..., l - 2^1, l - 2^0, l}"""
    out = {t}
    k = 0
    while (1 << k) <= t:                      # k = 0..⌊log2 t⌋
        out.add(t - (1 << k))
        k += 1
    if local:
        out |= set(range(max(0, t - local + 1), t + 1))
    return out


def spec_strided(t, l):
    """sparse_transformer.txt L197/L199(原文逐字):
    A_i^(1) = {t, t+1, ..., i} for t = max(0, i-l)   ← 注意含 i-l,共 l+1 个
    A_i^(2) = {j : (i-j) mod l = 0}
    并集口径(两个头合并成一层读取集合)。"""
    head1 = set(range(max(0, t - l), t + 1))
    head2 = {j for j in range(t + 1) if (t - j) % l == 0}
    return head1 | head2


def spec_fixed(t, l, c):
    """sparse_transformer.txt L218/L220-221(原文逐字):
    A_i^(1) = {j : ⌊j/l⌋ = ⌊i/l⌋}            (且 A_i ⊂ {j : j ≤ i},见 L226-228)
    A_i^(2) = {j : j mod l ∈ {t, t+1, ..., l}}, t = l - c
      → j mod l 只能取 0..l-1,故等价 {j : j mod l ≥ l-c}"""
    head1 = {j for j in range(t + 1) if j // l == t // l}
    head2 = {j for j in range(t + 1) if (j % l) >= l - c}
    return head1 | head2


def spec_bf1(t, b):
    """bf1.txt L130-139(式(1),把 j-2r 还原成 j-2^r):
    P(j) = {j, j-1, j-2, 0} ∪ {j-2^r : r ≥ 2};自块=token 级因果三角,其他被选块整块。"""
    j = t // b
    P = {j, j - 1, j - 2, 0} | {j - (1 << r) for r in range(2, 40) if (1 << r) <= j}
    P = {i for i in P if 0 <= i <= j}
    out = set()
    for i in P:
        if i == j:
            out |= set(range(i * b, t + 1))        # 因果三角
        else:
            out |= set(range(i * b, i * b + b))    # 整块
    return out


SPEC_CASES = [
    ("swa", lambda L, u: spec_swa(u, 1), lambda L: SWA(L, 1)),
    ("swa", lambda L, u: spec_swa(u, 3), lambda L: SWA(L, 3)),
    ("swa", lambda L, u: spec_swa(u, 512), lambda L: SWA(L, 512)),
    ("logsparse", lambda L, u: spec_logsparse(u), lambda L: LogSparse(L)),
    ("logsparse", lambda L, u: spec_logsparse(u, 1), lambda L: LogSparse(L, 1)),
    ("logsparse", lambda L, u: spec_logsparse(u, 8), lambda L: LogSparse(L, 8)),
    ("logsparse", lambda L, u: spec_logsparse(u, 512), lambda L: LogSparse(L, 512)),
    ("strided", lambda L, u: spec_strided(u, 1), lambda L: Strided(L, 1)),
    ("strided", lambda L, u: spec_strided(u, 8), lambda L: Strided(L, 8)),
    ("strided", lambda L, u: spec_strided(u, 512), lambda L: Strided(L, 512)),
    ("strided", lambda L, u: spec_strided(u, 2048), lambda L: Strided(L, 2048)),
    ("fixed", lambda L, u: spec_fixed(u, 8, 2), lambda L: Fixed(L, 8, 2)),
    ("fixed", lambda L, u: spec_fixed(u, 8, 8), lambda L: Fixed(L, 8, 8)),
    ("fixed", lambda L, u: spec_fixed(u, 512, 32), lambda L: Fixed(L, 512, 32)),
    ("fixed", lambda L, u: spec_fixed(u, 2048, 7), lambda L: Fixed(L, 2048, 7)),
    ("bf1", lambda L, u: spec_bf1(u, 4), lambda L: BF1(L, 4)),
    ("bf1", lambda L, u: spec_bf1(u, 8), lambda L: BF1(L, 8)),
    ("bf1", lambda L, u: spec_bf1(u, 64), lambda L: BF1(L, 64)),
]


@pytest.mark.parametrize("idx", range(len(SPEC_CASES)))
def test_spec_set_equality(idx):
    """逐位置(全部 u)+ 逐规则:实现出的 R(u) 必须等于从原文公式独立重写的集合。"""
    _, spec, make = SPEC_CASES[idx]
    L = 512
    rule = make(L)
    for u in range(L):
        got = rule.reads_set_py(u)
        want = {s for s in spec(L, u) if 0 <= s <= u}
        assert got == want, "%s u=%d 差集 缺=%s 多=%s" % (rule.name, u,
                                                         sorted(want - got)[:6], sorted(got - want)[:6])


@pytest.mark.parametrize("V", [4, 64, 2048])
def test_spec_pte_set_equality(V):
    rng = np.random.default_rng(5000 + V)
    L = 512
    ids = rng.integers(0, V, L, dtype=np.int32)
    for W in (1, 8, 512):
        rule = PTE(ids, W)
        for u in range(0, L, 7):
            got = rule.reads_set_py(u)
            want = {s for s in spec_pte_reads(ids, W, u) if s <= u}
            assert got == want, "PTE W=%d u=%d" % (W, u)


# ---------------------------------------------------------------- 手算小例子
def test_hand_examples():
    L = 4096
    # LogSparse:用户给的手算例子 t=13 → {13,12,11,9,5}
    r = LogSparse(L)
    assert r.reads_set_py(13) == {13, 12, 11, 9, 5}
    assert r.reads_set_py(16) == {16, 15, 14, 12, 8, 0}      # 2^4=16 打到 0 号位
    assert r.reads_set_py(1) == {1, 0}
    assert r.reads_set_py(0) == {0}
    assert int(r.keys_all(16)[16]) == 6                      # ⌊log2 16⌋+2 = 6
    # LogSparse+局部 8:t=13 → 局部 {6..13} ∪ {5,9,11} = {5..13}
    r8 = LogSparse(L, 8)
    assert r8.reads_set_py(13) == set(range(5, 14))
    assert int(r8.keys_all(13)[13]) == 9
    # strided l=8:t=20 → 头(1) {12..20} ∪ 头(2) {20,12,4}
    assert Strided(L, 8).reads_set_py(20) == set(range(13, 21)) | {12, 4}
    assert int(Strided(L, 8).keys_all(20)[20]) == 10          # l + ⌊t/l⌋ = 8+2
    # fixed l=8,c=2:t=13 → 块 {8..13} ∪ 列 {6,7}
    assert Fixed(L, 8, 2).reads_set_py(13) == set(range(8, 14)) | {6, 7}
    assert int(Fixed(L, 8, 2).keys_all(13)[13]) == 8          # (13 mod 8)+1 + 1*2
    # BF1 b=8:t=21 → 块 j=2,前驱 {1,0} → {0..7}∪{8..15}∪{16..21}
    assert BF1(L, 8).reads_set_py(21) == set(range(22))
    assert int(BF1(L, 8).keys_all(21)[21]) == 22
    # BF1 b=8:t=37 → j=4,前驱 {3,2,0}(无 j-4=0 重复) → {0..7}∪{16..23}∪{24..31}∪{32..37}
    assert BF1(L, 8).reads_set_py(37) == set(range(8)) | set(range(16, 38))
    assert int(BF1(L, 8).keys_all(37)[37]) == 30
    # SWA
    assert SWA(L, 3).reads_set_py(5) == {3, 4, 5}
    # PTE 手算:ids=[0,1,0],W=1 → r(0)=max(2,1)=2 使 0 号位仍可被 t=2 读到
    ids = np.array([0, 1, 0], dtype=np.int32)
    p = PTE(ids, 1)
    assert p.r.tolist() == [2, BIGP, BIGP]
    assert p.reads_set_py(2) == {0, 1, 2}
    assert p.reads_set_py(1) == {0, 1}      # r(0)=2 ≥ 1,故 0 号位 1 跳可读
    assert p.reads_set_py(0) == {0}


# ---------------------------------------------------------------- LogSparse 规格:键数与跳数
def test_logsparse_spec_key_count():
    """|R(t)| = ⌊log2 t⌋ + 2(t ≥ 1),t = 0 时 1 —— 独立于实现的计数。"""
    L = 4096
    keys = LogSparse(L).keys_all(L - 1)
    for t in range(L):
        want = len(spec_logsparse(t))
        assert int(keys[t]) == want, "t=%d 实现 %d 规格 %d" % (t, keys[t], want)
    for t in range(1, L):
        assert int(keys[t]) == t.bit_length() + 1
    # 与"区间"误读的数量级差:区间版是 2^⌊log2 t⌋+1,本例 t=4095 时 2049 vs 13
    assert int(keys[4095]) == 13


def test_logsparse_hop_bound_and_not_two():
    """L=2048 纯 LogSparse:最大跳 ≤ ⌊log2 L⌋+1 = 12,且跳数分布不退化到 2。"""
    L, t = 2048, 2047
    rng = np.random.default_rng(77)
    ids = rng.integers(0, 16, L, dtype=np.int32)
    rule = LogSparse(L)
    hop = hops_fast(rule, t).astype(np.int64)
    # 独立规格 BFS(显式邻接表,集合从原文定义从零重建)
    adj = [tuple(sorted(spec_logsparse(u))) for u in range(t + 1)]
    ref = np.full(t + 1, -1, dtype=np.int64)
    ref[t], frontier, k = 0, [t], 0
    while frontier and k < 64:
        k += 1
        nxt = []
        for u in frontier:
            for s in adj[u]:
                if ref[s] < 0:
                    ref[s] = k
                    nxt.append(s)
        frontier = nxt
    assert np.array_equal(hop, ref)
    assert hop.max() <= int(np.floor(np.log2(L))) + 1, "max=%d" % hop.max()
    assert hop.max() > 2, "跳数退化成了 2,说明读到的是区间而不是 2^k 点集"
    assert (hop[:t] > 2).mean() > 0.5           # 绝大多数来源要 >2 跳


@pytest.mark.parametrize("L", [64, 100, 256, 1024, 2048, 4096, 65536, 100000])
def test_logsparse_hop_equals_popcount(L):
    """纯 LogSparse 的精确闭式:hop(t→s) = popcount(t-s)(每跳恰好消掉一个二进制位)。"""
    t = L - 1
    hop = hops_fast(LogSparse(L), t).astype(np.int64)
    d = t - np.arange(t + 1)
    pop = np.array([bin(int(x)).count("1") for x in d])
    assert np.array_equal(hop, pop), "L=%d 首个差异 %s" % (L, np.flatnonzero(hop != pop)[:5])
    assert hop.max() <= int(np.floor(np.log2(L))) + 1


# ============================================================ #
# 受限缓存(读取边截断)相关测试                                   #
# R_cap(u) = R(u) ∩ [u-cap+1, u](FIFO:任何时刻只保留最近 cap 个位置) #
# ============================================================ #
def _cap_adj(rule, t, cap):
    return [tuple(sorted(s for s in rule.reads_set_py(u) if s >= u - cap + 1))
            for u in range(t + 1)]


def _brute_from_adj(adj, t, kmax=4096):
    hop = np.full(t + 1, -1, dtype=np.int64)
    hop[t] = 0
    frontier, k = [t], 0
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


@pytest.mark.parametrize("V", [4, 64, 2048])
def test_capped_bruteforce_L2048_cap256(V):
    """L=2048、cap=256:显式邻接表暴力 BFS vs 快速实现,逐来源对比所有截断规则。"""
    rng = np.random.default_rng(9000 + V)
    ids = rng.integers(0, V, L2048, dtype=np.int32)
    cap = 256
    for rule in make_rules(ids, L2048):
        for t in (L2048 - 1, 1500, 700):
            adj = _cap_adj(rule, t, cap)
            want = _brute_from_adj(adj, t)
            got = hops_fast(rule, t, kmax=4096, cap=cap).astype(np.int64)
            assert np.array_equal(got, want), "%s t=%d 首个差异 %s" % (
                rule.name, t, np.flatnonzero(got != want)[:5])


def test_capped_swa_identical_when_window_fits():
    """SWA(W' ≤ cap) 截断前后完全相同(截断只砍掉窗口外的边)。"""
    L, t = 4096, 4095
    for Wp, cap in [(64, 256), (256, 256), (3, 100), (512, 4096)]:
        rule = SWA(L, Wp)
        a = hops_fast(rule, t, kmax=4096).astype(np.int64)
        b = hops_fast(rule, t, kmax=4096, cap=cap).astype(np.int64)
        assert Wp <= cap
        assert np.array_equal(a, b), "W'=%d cap=%d" % (Wp, cap)


def test_capped_hops_not_smaller():
    """任何规则截断后跳数 ≥ 截断前(-1 视为 ∞)。"""
    L, t = 2048, 2047
    rng = np.random.default_rng(31)
    ids = rng.integers(0, 8, L, dtype=np.int32)
    for rule in make_rules(ids, L):
        for cap in (32, 256):
            a = hops_fast(rule, t, kmax=4096).astype(np.int64)
            b = hops_fast(rule, t, kmax=4096, cap=cap).astype(np.int64)
            ai = np.where(a < 0, 1 << 20, a)
            bi = np.where(b < 0, 1 << 20, b)
            assert (bi >= ai).all(), "%s cap=%d" % (rule.name, cap)


def test_capped_swa_analytic():
    """截断 SWA 的精确跳数 = ⌈d / (min(W',cap)-1)⌉。"""
    L, t = 65536, 65535
    for Wp, cap in [(23252, 31602), (512, 31602), (1000, 300)]:
        rule = SWA(L, Wp)
        Weff = min(Wp, cap)
        hop = hops_fast(rule, t, kmax=20000, cap=cap).astype(np.int64)
        d = t - np.arange(t + 1)
        want = np.ceil(d / (Weff - 1)).astype(np.int64)
        assert np.array_equal(hop, want), "W'=%d cap=%d" % (Wp, cap)


def test_capped_hop_lower_bound():
    """截断后每跳最多下移 cap-1,故 hop[s] ≥ ⌈(t-s)/(cap-1)⌉(所有规则,是硬下界)。"""
    L, t = 2048, 2047
    rng = np.random.default_rng(41)
    ids = rng.integers(0, 8, L, dtype=np.int32)
    d = t - np.arange(t + 1)
    for rule in make_rules(ids, L):
        for cap in (32, 256, 1000):
            hop = hops_fast(rule, t, kmax=4096, cap=cap).astype(np.int64)
            hi = np.where(hop < 0, 1 << 20, hop)
            assert (hi >= np.ceil(d / (cap - 1))).all(), "%s cap=%d" % (rule.name, cap)
