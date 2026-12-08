"""可见性规则的精确测试:next_occ、expiry 与 Frontier 都对照逐字写出的定义,逐位相等。"""
import random
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import torch
from pte.visibility import next_occ, expiry, nocc_x, dense_reference, Frontier


def _next_occ_loop(ids):
    L = len(ids); n = [L] * L; last = {}
    for t in range(L - 1, -1, -1):
        if ids[t] in last:
            n[t] = last[ids[t]]
        last[ids[t]] = t
    return n


def _mask_from_expiry(e):
    B, L = e.shape
    i = torch.arange(L)[:, None]; j = torch.arange(L)[None, :]
    return (j <= i)[None] & (i[None] <= e[:, None, :])


def _cases(rng, n=60):
    for _ in range(n):
        B = rng.choice([1, 2, 3]); L = rng.choice([1, 2, 5, 64, 65, 128, 257, 600])
        V = rng.choice([1, 2, 3, 7, 50, 10_000]); W = rng.choice([0, 1, 3, 8, 64, 512, L + 5])
        ids = torch.randint(0, V, (B, L))
        ctl = dict(sink=rng.choice([0, 0, 4]), win_only=rng.random() < 0.2,
                   seal=(rng.choice([(0, 1), (3, 10), (L // 2, L)]) if (rng.random() < 0.2 and L > 3) else None))
        if rng.random() < 0.3:
            cuts = sorted(rng.sample(range(1, L), min(L - 1, rng.choice([1, 2, 3]))))
            d = torch.zeros(B, L, dtype=torch.long)
            for c in cuts:
                d[:, c:] += 1
            ctl["doc_ids"] = d
        yield B, L, V, W, ids, ctl


def test_next_occ():
    rng = random.Random(0)
    for B, L, V, W, ids, _ in _cases(rng):
        n = next_occ(ids)
        for b in range(B):
            assert n[b].tolist() == _next_occ_loop(ids[b].tolist()), (B, L, V)


def test_expiry_matches_definition():
    rng = random.Random(1)
    for B, L, V, W, ids, ctl in _cases(rng, 200):
        e = expiry(ids, W, **ctl)
        assert bool((e >= torch.arange(L)[None, :]).all()) and int(e.max()) <= L - 1
        assert bool((nocc_x(e) <= L).all())
        got = _mask_from_expiry(e)
        ref = dense_reference(ids, W, **ctl)
        assert bool((got == ref).all()), (B, L, V, W, ctl, (got != ref).nonzero()[:5])


def test_expiry_window_exact():
    # 位置 1(类型 1,下一次出现在 3):距离 W 可见,距离 W+1 不可见;
    # 位置 0(类型 9,在 9 再现):查询 9 仍读取它(n=9 ≥ 9),查询 10 不再读取;
    # 位置 3 是类型 1 的最近位置:此后始终可见。
    ids = torch.tensor([[9, 1, 2, 1, 4, 5, 6, 7, 8, 9, 3]]); W = 3
    m = _mask_from_expiry(expiry(ids, W))[0]
    assert m[4, 1] and not m[5, 1]
    assert m[9, 0] and not m[10, 0]
    assert all(m[t, 3] for t in range(3, 11))
    assert m[10, 7] and m[10, 8] and m[10, 9] and m[10, 10] and not m[10, 1]   # 位置 4 无再现,是最近位置,故可见;位置 1 已被 3 替代且出窗


def test_frontier_matches_reference():
    rng = random.Random(2)
    for B, L, V, W, ids, _ in _cases(rng, 120):
        if L < 2:
            continue
        ref = dense_reference(ids, W)
        Lp = rng.choice([0, 1, max(0, W - 1), W, W + 1, L // 2, L - 1])
        Lp = min(Lp, L - 1)
        # cap = 各步存活数的最大值 + 1(当前位置写入时的瞬时峰值)
        alive = [int((ref[b, t]).sum()) for b in range(B) for t in range(L)]
        cap = max(alive) + 1
        fr = Frontier(B, cap, W, "cpu")
        pairs = fr.seed([ids[b, :Lp].tolist() for b in range(B)])
        for b in range(B):
            got = sorted(p for _, p in pairs[b])
            want = ref[b, Lp].nonzero().flatten().tolist() if Lp < L else []
            want = [p for p in want if p < Lp]
            assert got == want, ("seed", B, L, W, Lp, b, got, want)
        for t in range(Lp, L):
            vis = fr.visible(torch.full((B,), t, dtype=torch.long))
            for b in range(B):
                got = sorted(fr.pos[b, vis[b]].tolist()) + [t]
                want = ref[b, t].nonzero().flatten().tolist()
                assert got == want, ("step", B, L, V, W, Lp, t, b, got, want)
            fr.write([t] * B, ids[:, t].tolist())
            for b in range(B):
                # 写入后的槽表 = C(t) = 下一步读取的历史位置
                if t + 1 < L:
                    want = ref[b, t + 1].nonzero().flatten().tolist()[:-1]
                    assert fr.alive_positions(b) == want, ("C(t)", B, L, W, t, b)


def test_frontier_variable_t():
    # 各行不同的 t:逐行独立
    rng = random.Random(3)
    ids = torch.randint(0, 5, (3, 200)); W = 8
    ref = dense_reference(ids, W)
    fr = Frontier(3, 64, W, "cpu")
    starts = [0, 37, 100]
    fr.seed([ids[b, :s].tolist() for b, s in enumerate(starts)])
    ts = list(starts)
    for _ in range(90):
        vis = fr.visible(torch.tensor(ts))
        for b in range(3):
            got = sorted(fr.pos[b, vis[b]].tolist()) + [ts[b]]
            assert got == ref[b, ts[b]].nonzero().flatten().tolist()
        fr.write(ts, [int(ids[b, ts[b]]) for b in range(3)])
        ts = [t + 1 for t in ts]




def test_frontier_begin_end():
    # begin 之后 visible(t) = S(t)(含当前位置与同类型旧位置),end 之后 = C(t)
    rng = random.Random(4)
    for B, L, V, W, ids, _ in _cases(rng, 60):
        if L < 2:
            continue
        ref = dense_reference(ids, W)
        cap = max(int(ref[b, t].sum()) for b in range(B) for t in range(L)) + 1
        fr = Frontier(B, cap, W, "cpu")
        fr.seed([[] for _ in range(B)])
        for t in range(L):
            fr.begin([t] * B, ids[:, t].tolist())
            vis = fr.visible(torch.full((B,), t, dtype=torch.long))
            for b in range(B):
                assert sorted(fr.pos[b, vis[b]].tolist()) == ref[b, t].nonzero().flatten().tolist(), (B, L, V, W, t, b)
            fr.end()
            for b in range(B):
                if t + 1 < L:
                    assert fr.alive_positions(b) == ref[b, t + 1].nonzero().flatten().tolist()[:-1]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("ok", name)
