# -*- coding: utf-8 -*-
"""图距离与两层点连通度的精确测量:对每个采样查询 t、全部来源 s<t,算读取图上的最小跳数 hop(s,t)。

可见性与 visibility.expiry 同一定义:s 对 t 可读 ⟺ s ≤ t ≤ r(s),r(s)=max(n(s), s+W),
n(s) 为 s 的下一次同符号出现(无则 +∞)。跳数递推(每跳 O(t),精确):
    S_1(t) = {s ≤ t : r(s) ≥ t}
    S_{k+1}(t) = {s ≤ t : nxt_k(s) ≤ r(s)},  nxt_k(s) = min{u ∈ S_k(t) : u ≥ s}
理由:s 经 u 到 t 需 s ≤ u ≤ r(s) 且 u ∈ S_k(t);取最近的 u 即可。

    python -m pte.measure.graph --selftest
    python -m pte.measure.graph --corpus /home/lyy2/corpus_clean.jsonl --tokenizer /home/lyy2/qwen3_8b \
        --W 512 --ndocs 6 --stream 1000000 --every 2048 --out /home/lyy2/reach_hops.json
"""
from __future__ import annotations
import argparse, json, time
import numpy as np

BIG = np.int64(1) << 50


def next_occ(ids):
    """n(s):下一次同符号出现位置;无则 BIG。O(L)。"""
    ids = np.asarray(ids, dtype=np.int64)
    L = len(ids)
    n = np.full(L, BIG, dtype=np.int64)
    last = {}
    for s in range(L - 1, -1, -1):
        v = int(ids[s])
        n[s] = last.get(v, BIG)
        last[v] = s
    return n


def r_of(ids, W):
    n = next_occ(ids)
    ar = np.arange(len(ids), dtype=np.int64)
    return np.maximum(n, ar + W)


def hops_at(r, t, kmax=64):
    """返回 hop[0..t]:每个源 s 到查询 t 的最小跳数(0 表示 s==t;未在 kmax 内可达记 -1)。"""
    rt = r[: t + 1]
    ar = np.arange(t + 1, dtype=np.int64)
    hop = np.full(t + 1, -1, dtype=np.int32)
    hop[t] = 0
    S = rt >= t                                  # 一跳:直接可见
    hop[S & (hop < 0)] = 1
    k = 1
    while not S.all() and k < kmax:
        pos = np.where(S, ar, BIG)
        nxt = np.minimum.accumulate(pos[::-1])[::-1]     # 最近的 S 内位置 u ≥ s
        S2 = nxt <= rt
        newly = S2 & ~S
        k += 1
        hop[newly] = k
        S = S2
        if not newly.any():
            break
    return hop


def n2_at(r, t):
    """N2[s] = (A²)[t,s] = 从 s 两跳到 t 的中继个数。A[t,s] ⟺ s ≤ t ≤ r(s)。

    中继 m 必须同时满足 A[m,s](即 s ≤ m ≤ r(s))与 A[t,m](即 m ≤ t ≤ r(m))
    ⟹ m ∈ [s, min(r(s), t)] 且 r(m) ≥ t。后者只与 t 有关 ⟹ 前缀和 O(t) 出全部 s。
    与布尔幂的关系:把 `|` 换成 `+`,最小跳数只看 A² 是否非零,N2 看它多大。
    """
    L = t + 1
    ar = np.arange(L, dtype=np.int64)
    vis1 = (r[:L] >= t).astype(np.int64)          # m 直接可见于 t
    cs = np.concatenate([np.zeros(1, dtype=np.int64), np.cumsum(vis1)])
    hi = np.minimum(r[:L], t)                     # 中继上界
    return cs[hi + 1] - cs[ar]


# ---------------- 自检:与布尔矩阵幂、与 model.py 语义逐位对拍 ----------------
def _dense_vis(ids, W):
    L = len(ids); r = r_of(ids, W); ar = np.arange(L)
    return (ar[None, :] <= ar[:, None]) & (ar[:, None] <= r[None, :])   # A[t,s]


def selftest():
    import random
    rng = random.Random(0)
    ok = True
    for trial in range(40):
        L = rng.choice([64, 128, 257, 400])
        V = rng.choice([2, 4, 12, 40, 300])
        W = rng.choice([1, 4, 16, 64])
        ids = [rng.randrange(V) for _ in range(L)]
        A = _dense_vis(ids, W)
        same_sem = True
        P = A.astype(np.int64); Pk = P.copy(); hop_ref = np.full((L, L), -1, dtype=np.int32)
        np.fill_diagonal(hop_ref, 0)
        for k in range(1, 65):                     # 与 hops_at 的 kmax=64 对齐
            hit = (Pk > 0) & (hop_ref < 0)
            hop_ref[hit] = k
            if hit.sum() == 0 and k > 1:
                break
            Pk = ((Pk @ P) > 0).astype(np.int64)
        r = r_of(ids, W)
        same_hop = True
        for t in (L // 3, L // 2, L - 1):
            h = hops_at(r, t)
            ref = hop_ref[t, : t + 1]
            same_hop &= bool((h == ref).all())
        ok &= same_sem and same_hop
        if not (same_sem and same_hop):
            print("  FAIL L=%d V=%d W=%d sem=%s hop=%s" % (L, V, W, same_sem, same_hop))
    # N2 与整数矩阵幂逐位对拍(布尔幂的 | 换成 +)
    same_n2 = True
    for trial in range(20):
        L = rng.choice([64, 128, 257]); V = rng.choice([2, 4, 12, 40]); W = rng.choice([1, 4, 16, 64])
        ids = [rng.randrange(V) for _ in range(L)]
        A = _dense_vis(ids, W).astype(np.int64)
        A2 = A @ A
        r = r_of(ids, W)
        for t in (L // 3, L // 2, L - 1):
            same_n2 &= bool((n2_at(r, t) == A2[t, : t + 1]).all())
    print("  N2 vs 整数矩阵幂 (A²)[t,s]:", "一致" if same_n2 else "不一致"); ok &= same_n2
    ids = [0, 1] * 6; r = r_of(ids, 1); h = hops_at(r, 5)
    print("  abab W=1: hop(s=0→t=5)=%d (期望 3)" % h[0]); ok &= h[0] == 3
    ids = [rng.randrange(4) for _ in range(2000)]; r = r_of(ids, 8); h = hops_at(r, 1999)
    print("  4 符号随机序列 W=8 L=2000: 最大跳数 %d(应远大于 3)" % h.max()); ok &= h.max() > 3
    print("SELFTEST", "PASS" if ok else "FAIL")
    return ok



# ---------------- 电池模式:答案位 → 读出端 的最小跳数随 W 的变化 ----------------
def r_from_n(n, W):
    """r(s)=max(n(s), s+W)。n 只与 ids 有关,可跨 W 复用(next_occ 是 Python 循环,别重算)。"""
    return np.maximum(n, np.arange(len(n), dtype=np.int64) + W)


def battery(a):
    """对电池每条题算「答案 token → 读出端」的最小跳数,W 逐档扫。

    问题(2026-09-01 用户提出):W 从 512 加到 4096,窗外档准确率纹丝不动。这有两种读法 ——
      A 通道确实变宽(跳数下降)而准确率不动 ⟹ 边际收益归零;
      B 跳数根本没变(W=512 时就已是最小跳数)⟹ 自变量没动过,平坦什么也不证明。
    本模式直接量跳数分布来分辨。附带报读出端一跳可见键数(fan-in):跳数不变而 fan-in
    变大 = 「多给的键落在已经可达的位置上」。
    """
    from transformers import AutoTokenizer
    from pte.eval.qa import build_items
    tk = AutoTokenizer.from_pretrained(a.tokenizer)
    docs = [json.loads(l)["text"] for l in open(a.corpus, encoding="utf-8")]
    rows = [json.loads(l) for l in open(a.battery, encoding="utf-8")]
    items = build_items(a.battery, a.corpus, tk)          # 与评测逐字同一条提示
    # build_items 的过滤:gold 非空、问句 token ≤64。这里复刻以对齐行号。
    keep = [r for r in rows
            if docs[r["doc"]][r["anchor"]:r["anchor"] + r["alen"]].strip()
            and len(tk("\n" + r["q"], add_special_tokens=False)["input_ids"]) <= 64]
    assert len(keep) == len(items), "行号未对齐 %d vs %d" % (len(keep), len(items))
    HEAD = "<|im_start|>user\n请阅读下面这篇材料:\n"
    nhead = len(tk(HEAD, add_special_tokens=False)["input_ids"])
    Ws = [int(x) for x in a.Wlist.split(",")]
    fo = open(a.perq, "w", encoding="utf-8")
    pre_cache = {}
    t0 = time.time()
    for j, (r, (ids, gold, kind)) in enumerate(zip(keep, items)):
        L = len(ids)
        if r["doc"] not in pre_cache:
            pre_cache[r["doc"]] = len(tk(docs[r["doc"]][:r["anchor"]],
                                         add_special_tokens=False)["input_ids"])
        # ⚠前缀 token 数按 anchor 处切,与 rl_verdict/covband 的距离口径一致
        a0 = nhead + pre_cache[r["doc"]]
        na = max(1, len(tk(docs[r["doc"]][r["anchor"]:r["anchor"] + r["alen"]],
                           add_special_tokens=False)["input_ids"]))
        span = list(range(a0, min(a0 + na, L)))
        if not span:
            continue
        t = L - 1
        n = next_occ(ids)
        rec = {"i": j, "dist": L - a0, "L": L, "na": len(span)}
        for W in Ws:
            r = r_from_n(n, W)
            h = hops_at(r, t, a.kmax)
            hs = [int(h[k]) for k in span if k <= t]
            rec["hop_min_W%d" % W] = min(hs)
            rec["hop_max_W%d" % W] = max(hs)
            # 跨度覆盖度:答案 token 中**一跳可见**的比例(连续量)。
            # 🚨cmin(=是否至少一个幸存)与 cmed(中位覆写深度)行为相反,这一项正好夹在中间:
            #   读出「3,847,000」「国际清算银行」靠一个锚点 token 拼不出来,要跨度的大部分。
            rec["cov1_W%d" % W] = sum(1 for x in hs if x == 1) / len(hs)
            rec["fan1_W%d" % W] = int((h[:t] == 1).sum())
            n2 = n2_at(r, t)
            v2 = [int(n2[k]) for k in span if k <= t]
            rec["n2_min_W%d" % W] = min(v2)
            rec["n2_med_W%d" % W] = float(np.median(v2))
        fo.write(json.dumps(rec) + "\n")
        if (j + 1) % 200 == 0:
            print("  %d/%d  %.0fs" % (j + 1, len(items), time.time() - t0), flush=True)
    fo.close()
    print("REACH_BATTERY_DONE → %s" % a.perq)


# ---------------- 语料测量 ----------------
DIST_EDGES = [0, 512, 2048, 8192, 32768, 131072, 1 << 40]


def measure(ids, W, every, name, kmax=64):
    L = len(ids)
    r = r_of(ids, W)
    n = next_occ(ids)
    ts = list(range(every, L, every)) + [L - 1]
    hist = {}
    per_t = []
    t0 = time.time()
    for t in ts:
        h = hops_at(r, t, kmax)
        src = h[:t]
        d = t - np.arange(t)
        db = np.searchsorted(DIST_EDGES, d, side="right") - 1
        for b in np.unique(db):
            m = db == b
            vals, cnts = np.unique(src[m], return_counts=True)
            for v, c in zip(vals.tolist(), cnts.tolist()):
                hist[(int(b), int(v))] = hist.get((int(b), int(v)), 0) + c
        F = np.where(n[:t] > t - 1)[0]
        Fg = np.diff(np.concatenate([F, [t]])) if len(F) else np.array([t])
        per_t.append(dict(t=int(t), Vt=int(len(F)), max_hop=int(src.max()),
                          frac_le2=float((src <= 2).mean()), frac_le3=float((src <= 3).mean()),
                          gap_max=int(Fg.max()), gap_mean=float(Fg.mean())))
    dt = time.time() - t0
    tot = sum(hist.values())
    byhop = {}
    for (b, v), c in hist.items():
        byhop[v] = byhop.get(v, 0) + c
    print("\n[%s] L=%d W=%d 采样查询 %d 个 源对总数 %d  %.0fs" % (name, L, W, len(ts), tot, dt))
    cum = 0
    for k in sorted(byhop):
        cum += byhop[k]
        print("   hop=%2d: %10d (%.4f%%)  累计 ≤%d: %.5f" % (k, byhop[k], 100 * byhop[k] / tot, k, cum / tot))
    print("   最大跳数(全部查询,全部源) = %d" % max(p["max_hop"] for p in per_t))
    print("   ≤2 跳最差查询: %.5f  ≤3 跳最差查询: %.5f" % (min(p["frac_le2"] for p in per_t), min(p["frac_le3"] for p in per_t)))
    print("   前沿间距: max 最大 %d, mean 最大 %.1f (W=%d)" % (max(p["gap_max"] for p in per_t), max(p["gap_mean"] for p in per_t), W))
    print("   按距离分档 ≤2 跳比例:")
    for b in range(len(DIST_EDGES) - 1):
        tb = sum(c for (bb, v), c in hist.items() if bb == b)
        if tb == 0:
            continue
        le2 = sum(c for (bb, v), c in hist.items() if bb == b and 0 <= v <= 2)
        mx = max(v for (bb, v), c in hist.items() if bb == b)
        print("     %7d-%-7s n=%10d  ≤2跳 %.5f  最大 %d" % (DIST_EDGES[b], DIST_EDGES[b + 1] if DIST_EDGES[b + 1] < 1 << 39 else "∞", tb, le2 / tb, mx))
    return dict(name=name, L=L, W=W, byhop={int(k): int(v) for k, v in byhop.items()}, per_t=per_t,
                bydist={"%d" % b: {str(v): c for (bb, v), c in hist.items() if bb == b} for b in range(len(DIST_EDGES) - 1)})


def diagnose(ids, W, t, topk=3):
    """解剖:找到到查询 t 跳数最大的源,打印其到 t 之间各位置的复现间隔统计。
    w=0 时一个位置 s 只在 [s, n(s)] 内可读 ⟹ 高频符号(复现间隔小)几乎不能当中继。"""
    ids = np.asarray(ids)
    r = r_of(ids, W)
    n = next_occ(ids)
    h = hops_at(r, t)
    src = h[:t]
    mx = int(src.max())
    cand = np.where(src == mx)[0]
    print("   查询 t=%d 最大跳数 %d,达此跳数的源 %d 个,举例 s=%d(距离 %d)"
          % (t, mx, len(cand), cand[0], t - cand[0]))
    s0 = int(cand[0])
    gap = np.where(n[s0:t] >= BIG, t - np.arange(s0, t), n[s0:t] - np.arange(s0, t))
    q = np.percentile(gap, [50, 75, 90, 99])
    print("   区间 [%d,%d) 的复现间隔 n(s)-s:中位 %.0f  p75 %.0f  p90 %.0f  p99 %.0f  最大 %d"
          % (s0, t, q[0], q[1], q[2], q[3], gap.max()))
    print("   其中间隔 <8 的占 %.1f%%,<32 的占 %.1f%%(w=0 时这些位置只能当极短距离的中继)"
          % (100 * (gap < 8).mean(), 100 * (gap < 32).mean()))
    # 逐跳落点
    path, cur, k = [s0], s0, mx
    while k > 1:
        reach = np.where((np.arange(t + 1) > cur) & (np.arange(t + 1) <= r[cur]))[0]
        nxt = reach[np.argmin(h[reach])] if len(reach) else None
        if nxt is None:
            break
        path.append(int(nxt)); cur = int(nxt); k = int(h[cur])
    path.append(t)
    print("   一条最短路径的落点:%s" % " -> ".join(str(x) for x in path))
    print("   落点间的跨度:%s" % [path[i + 1] - path[i] for i in range(len(path) - 1)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--battery", default="", help="电池模式:量答案位→读出端的最小跳数")
    ap.add_argument("--Wlist", default="1,512,1024,2048,4096")
    ap.add_argument("--perq", default="/home/lyy2/logs/hops_perq.jsonl")
    ap.add_argument("--kmax", type=int, default=64)
    ap.add_argument("--corpus", default="/home/lyy2/corpus_clean.jsonl")
    ap.add_argument("--tokenizer", default="/home/lyy2/qwen3_8b")
    ap.add_argument("--W", default="512")
    ap.add_argument("--ndocs", type=int, default=6, help="取最长的 N 篇单独测")
    ap.add_argument("--stream", type=int, default=0, help=">0:再拼接一条到该 token 数的流")
    ap.add_argument("--every", type=int, default=2048)
    ap.add_argument("--out", default="")
    ap.add_argument("--diag", type=int, default=0,
                    help=">0:对最差查询解剖最长路径,打印瓶颈区间的复现间隔分布(回答「为什么 w=0 要十跳」)")
    a = ap.parse_args()
    if a.selftest:
        raise SystemExit(0 if selftest() else 1)
    if a.battery:
        raise SystemExit(battery(a))
    from transformers import AutoTokenizer
    tk = AutoTokenizer.from_pretrained(a.tokenizer)
    docs = [json.loads(l)["text"] for l in open(a.corpus, encoding="utf-8")]
    order = sorted(range(len(docs)), key=lambda i: -len(docs[i]))
    res = []
    Ws = [int(w) for w in a.W.split(",")]
    single = [(i, tk(docs[i], add_special_tokens=False)["input_ids"]) for i in order[: a.ndocs]]
    stream = None
    if a.stream:
        buf = []
        for i in order:
            buf.extend(tk(docs[i], add_special_tokens=False)["input_ids"])
            if len(buf) >= a.stream:
                break
        stream = np.asarray(buf[: a.stream])
    for W in Ws:
        for i, ids in single:
            res.append(measure(np.asarray(ids), W, a.every, "doc%d" % i))
        if stream is not None:
            res.append(measure(stream, W, max(a.every, a.stream // 200), "stream%dk" % (a.stream // 1000)))
            if a.diag:
                print("   --- 最长路径解剖(W=%d) ---" % W)
                diagnose(stream, W, len(stream) - 1)
    if a.out:
        json.dump(res, open(a.out, "w"), ensure_ascii=False)
    print("REACH_HOPS_DONE")


if __name__ == "__main__":
    main()
