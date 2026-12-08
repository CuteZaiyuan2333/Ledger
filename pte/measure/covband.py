# -*- coding: utf-8 -*-
"""槽位刷新 × 答案距离 的分档(纯 CPU,离线重判已有 dump)。

两套刷新口径,同一次扫描里一起算:

**比例口径(旧)**:对每条题取答案所在的 token 段,统计其中多少个 token 的类型在该
token 之后的提示里还会再出现。二值判据的平均,取值 0..1。

**次数口径(新,2026-09-01)**:对答案段每个 token,数它的类型**在其后出现了几次**
—— 那是这份信息被迫穿过的再概括轮数(每一次同型出现都把该类型的键改写成一个新的
概括,旧的那次出现不再有自己的键)。逐题按 min/中位/均值/max 聚合。
比例口径是它的二值退化:`比例 < 100%` ⟺ `cmin == 0`(至少一个答案 token 的键原样
存活),所以次数口径把旧表里最大的那一档(100%,n=814)继续切开。

距离定义与 rl_verdict 一致:锚点到文档尾。

🚨一期那张表(0.0/15.0/26.2/42.2pp)出自裁切版测试集(材料裁到 4096,答案距离
最大 4087),只覆盖 4k 以内;本工具在无截断测试集上重算。

    python -m pte.measure.covband --selftest
    python -m pte.measure.covband --battery /home/lyy2/qpool_held_big.jsonl \
        --ref  teacher=/home/lyy2/paper_eval/big_teacher.jsonl \
        --arm  r1it50=/home/lyy2/paper_eval/big_r1it50.jsonl --badgold
"""
from __future__ import annotations
import argparse, glob, json, math, statistics
from collections import Counter

COV_BANDS = (("0%", -1e-9, 1e-9), ("<50%", 1e-9, 0.5), ("50-99%", 0.5, 1.0 - 1e-9),
             ("100%", 1.0 - 1e-9, 2.0))
CNT_BANDS = (("0", 0, 1), ("1", 1, 2), ("2", 2, 3), ("3-5", 3, 6), ("6-10", 6, 11),
             ("11-30", 11, 31), ("31-100", 31, 101), ("100+", 101, 1 << 30))
DIST_BANDS = (("<2k", 0, 2048), ("2-4k", 2048, 4096), ("4-8k", 4096, 8192),
              ("8-12k", 8192, 12288), ("12k+", 12288, 1 << 40))
XBANDS = (("<4k", 0, 4096), ("4-8k", 4096, 8192), ("8k+", 8192, 1 << 40))
AGGS = ("cmin", "cmed", "cmean", "cmax")


def _norm_row(r, k):
    """两种 dump 格式:dump_eval 带 i/text;evalqa --out 是按电池顺序、字段名 gen。"""
    if "text" not in r:
        r["text"] = r.get("gen", "")
    r.setdefault("i", k)
    return r


def load_arm(spec, world=4):
    files = sorted(glob.glob(spec))
    assert files, "臂文件不存在: %s" % spec
    if len(files) == 1 and ".rank" not in files[0]:
        rows = {}
        for k, l in enumerate(open(files[0], encoding="utf-8")):
            r = _norm_row(json.loads(l), k)
            rows[int(r["i"])] = r
        return rows
    rows = {}
    for f in files:
        rk = int(f.rsplit(".rank", 1)[1].split(".")[0])
        for j, l in enumerate(open(f, encoding="utf-8")):
            rows[rk + j * world] = _norm_row(json.loads(l), rk + j * world)
    return rows


def seg_of(ids, offs, a0, a1):
    return [k for k in range(len(ids)) if offs[k][0] < a1 and offs[k][1] > a0]


def cnt_of(ids, offs, a0, a1):
    """→ 答案段每个 token 的「其后同型出现次数」列表(该 token 的键被改写的轮数)。"""
    seg = seg_of(ids, offs, a0, a1)
    if not seg:
        return []
    need = set(ids[k] for k in seg)
    out, seen = {}, {}
    for k in range(len(ids) - 1, -1, -1):
        t = ids[k]
        if t in need:
            out[k] = seen.get(t, 0)
        seen[t] = seen.get(t, 0) + 1
    return [out[k] for k in seg]


def cov_of(ids, offs, a0, a1):
    """返回 (刷新比例, 答案 token 数)。刷新 = 该 token 的类型在其后的提示里再次出现。"""
    c = cnt_of(ids, offs, a0, a1)
    if not c:
        return None, 0
    return sum(1 for v in c if v > 0) / len(c), len(c)


def aggs_of(c):
    if not c:
        return None
    return {"cmin": min(c), "cmed": statistics.median(c),
            "cmean": sum(c) / len(c), "cmax": max(c)}


def band_of(v, bands):
    for name, lo, hi in bands:
        if lo <= v < hi:
            return name
    return bands[-1][0]


def mwu_z(x, y):
    """Mann-Whitney 秩和 z(带并列修正)。z>0 表示 x 整体偏大。"""
    n1, n2 = len(x), len(y)
    if n1 < 3 or n2 < 3:
        return 0.0
    al = sorted([(v, 0) for v in x] + [(v, 1) for v in y])
    ranks, i = [0.0] * len(al), 0
    while i < len(al):
        j = i
        while j + 1 < len(al) and al[j + 1][0] == al[i][0]:
            j += 1
        r = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[k] = r
        i = j + 1
    R1 = sum(ranks[k] for k in range(len(al)) if al[k][1] == 0)
    U1 = R1 - n1 * (n1 + 1) / 2.0
    N = n1 + n2
    tie = sum(t ** 3 - t for t in Counter(v for v, _ in al).values())
    sd = ((n1 * n2 / 12.0) * ((N + 1) - tie / (N * (N - 1.0)))) ** 0.5
    return (U1 - n1 * n2 / 2.0) / sd if sd > 0 else 0.0


def selftest():
    ok = True
    # ids = [A B C A D A]:A 在下标 0/3/5,B C D 各一次
    ids = [10, 11, 12, 10, 13, 10]
    offs = [(i, i + 1) for i in range(6)]
    c = cnt_of(ids, offs, 0, 1)
    print("  [A@0] 其后同型 2 次: %s (期望 [2])" % c); ok &= c == [2]
    c = cnt_of(ids, offs, 3, 4)
    print("  [A@3] 其后同型 1 次: %s (期望 [1])" % c); ok &= c == [1]
    c = cnt_of(ids, offs, 5, 6)
    print("  [A@5] 末位:         %s (期望 [0])" % c); ok &= c == [0]
    c = cnt_of(ids, offs, 0, 3)
    print("  [A B C] 段:         %s (期望 [2,0,0])" % c); ok &= c == [2, 0, 0]
    g = aggs_of(c)
    print("  聚合: min=%d med=%.1f mean=%.3f max=%d (期望 0/0.0/0.667/2)" %
          (g["cmin"], g["cmed"], g["cmean"], g["cmax"]))
    ok &= g["cmin"] == 0 and abs(g["cmean"] - 2 / 3) < 1e-9 and g["cmax"] == 2
    # 比例口径必须是次数口径的二值退化
    r, n = cov_of(ids, offs, 0, 3)
    print("  比例口径 %.3f (期望 0.333) n=%d" % (r, n)); ok &= abs(r - 1 / 3) < 1e-9 and n == 3
    # 比例<100% ⟺ cmin==0
    r2, _ = cov_of(ids, offs, 0, 1)
    g2 = aggs_of(cnt_of(ids, offs, 0, 1))
    print("  比例 %.2f 且 cmin %d ⟹ 100%%⟺cmin≥1 一致: %s" %
          (r2, g2["cmin"], (r2 > 0.999) == (g2["cmin"] >= 1)))
    ok &= (r2 > 0.999) == (g2["cmin"] >= 1)
    # MWU 方向
    z = mwu_z([5, 6, 7, 8, 9], [1, 2, 3, 4, 5])
    print("  MWU z=%.2f (期望 >0)" % z); ok &= z > 0
    print("SELFTEST", "PASS" if ok else "FAIL")
    return ok



def logit_fit(X, y, cid):
    """带簇稳健(按题号聚簇)标准误的逻辑回归。→ (beta, se)"""
    import numpy as np
    from collections import defaultdict
    n, p = X.shape
    b = np.zeros(p)
    for _ in range(80):
        mu = 1.0 / (1.0 + np.exp(-np.clip(X @ b, -30, 30)))
        W = np.clip(mu * (1 - mu), 1e-9, None)
        H = (X * W[:, None]).T @ X + 1e-8 * np.eye(p)
        step = np.linalg.solve(H, X.T @ (y - mu))
        b = b + step
        if np.max(np.abs(step)) < 1e-11:
            break
    mu = 1.0 / (1.0 + np.exp(-np.clip(X @ b, -30, 30)))
    W = np.clip(mu * (1 - mu), 1e-9, None)
    bread = np.linalg.inv((X * W[:, None]).T @ X + 1e-8 * np.eye(p))
    u = X * (y - mu)[:, None]
    S = defaultdict(lambda: np.zeros(p))
    for k in range(n):
        S[cid[k]] += u[k]
    meat = np.zeros((p, p))
    for v in S.values():
        meat += np.outer(v, v)
    V = bread @ meat @ bread
    return b, np.sqrt(np.diag(V))


def fit_report(common, Jr, Ja, dist, agg, rname, nm, key="cmin"):
    """联合拟合 hit ~ 配置 + log2(1+次数) + log2(距离) + 配置×两者。

    交互项 `配置×log2次数` = 掩码配置每多一倍再概括轮数、相对教师额外损失多少 logit。
    这是把「次数」与「距离」分开、且不靠分档的判据。教师同题同行,按题号聚簇。
    """
    import numpy as np
    import math
    rowsX, rowsy, cid = [], [], []
    for i in common:
        x = math.log2(1.0 + agg[i][key])
        d = math.log2(max(dist[i], 1))
        for a, J in ((0.0, Jr), (1.0, Ja)):
            rowsX.append([1.0, a, x, a * x, d, a * d])
            rowsy.append(1.0 if J[i] > 0 else 0.0)
            cid.append(i)
    X = np.array(rowsX); y = np.array(rowsy)
    b, se = logit_fit(X, y, cid)
    names = ["截距", "配置(%s)" % nm, "log2(1+%s)" % key, "配置×log2次数",
             "log2(距离)", "配置×log2距离"]
    print("  [F] 联合逻辑回归 (%s 与 %s 同题配对,簇稳健 SE,n=%d 行):" % (nm, rname, len(y)))
    print("    %-16s %9s %8s %8s" % ("项", "系数", "SE", "z"))
    for k in range(len(b)):
        print("    %-16s %9.4f %8.4f %8.2f" % (names[k], b[k], se[k], b[k] / se[k]))



def _ll(X, y, b):
    import numpy as np
    z = np.clip(X @ b, -30, 30)
    return float(np.sum(y * z - np.log1p(np.exp(z))))


def shape_compare(common, Jr, Ja, dist, agg, rname, nm, key="cmin"):
    """再概括轮数 k 的代价形状:∝k(几何衰减) / ∝√k / ∝log k / 只有「是否>0」的阶跃。

    四个模型参数个数相同、样本相同,直接比对数似然。若 log 形显著优于线性形,
    则代价随轮数**次线性**增长 —— 与「每轮乘一个衰减因子」的模型不相容。
    """
    import numpy as np, math
    ks = [agg[i][key] for i in common]
    sc = max(1.0, float(np.mean(ks)))
    shapes = {
        "线性 k/均值": lambda c: c / sc,
        "√k":          lambda c: math.sqrt(c) / math.sqrt(sc),
        "log2(1+k)":   lambda c: math.log2(1.0 + c),
        "阶跃 1[k>0]": lambda c: 1.0 if c > 0 else 0.0,
    }
    print("  [G] 代价形状比较 (%s,%s):" % (nm, key))
    print("    %-12s %12s %14s %8s" % ("形状", "对数似然", "配置×形状", "z"))
    best = None
    for name, f in shapes.items():
        rowsX, rowsy, cid = [], [], []
        for i in common:
            x = f(agg[i][key]); d = math.log2(max(dist[i], 1))
            for a, J in ((0.0, Jr), (1.0, Ja)):
                rowsX.append([1.0, a, x, a * x, d, a * d])
                rowsy.append(1.0 if J[i] > 0 else 0.0)
                cid.append(i)
        X = np.array(rowsX); y = np.array(rowsy)
        b, se = logit_fit(X, y, cid)
        ll = _ll(X, y, b)
        print("    %-12s %12.2f %14.4f %8.2f" % (name, ll, b[3], b[3] / se[3]))
        if best is None or ll > best[1]:
            best = (name, ll)
    print("    最优形状: %s" % best[0])
    # 二次项检验:log 形上再加 (log2(1+k))^2 的交互,看是否还需要弯曲
    rowsX, rowsy, cid = [], [], []
    for i in common:
        x = math.log2(1.0 + agg[i][key]); d = math.log2(max(dist[i], 1))
        for a, J in ((0.0, Jr), (1.0, Ja)):
            rowsX.append([1.0, a, x, a * x, x * x, a * x * x, d, a * d])
            rowsy.append(1.0 if J[i] > 0 else 0.0)
            cid.append(i)
    X = np.array(rowsX); y = np.array(rowsy)
    b, se = logit_fit(X, y, cid)
    print("    log 形加二次交互: 系数 %.4f  z=%.2f (|z|<2 ⟹ 直线足够)" % (b[5], b[5] / se[5]))
    # 共线性
    xs = np.array([math.log2(1.0 + agg[i][key]) for i in common])
    ds = np.array([math.log2(max(dist[i], 1)) for i in common])
    print("    共线性 corr(log2(1+%s), log2(距离)) = %.3f" % (key, float(np.corrcoef(xs, ds)[0, 1])))


def _tab(common, Jr, Ja, key, bands, rname, nm, vals, extra=None):
    print("    %-8s %6s %8s %8s %8s %10s" % ("档", "n", rname, nm, "缺口", "均次数"))
    for b, lo, hi in bands:
        g = [i for i in common if lo <= vals[i] < hi]
        if len(g) < 5:
            if g:
                print("    %-8s %6d %8s" % (b, len(g), "(n<5)"))
            continue
        pr = 100 * sum(Jr[i] > 0 for i in g) / len(g)
        pa = 100 * sum(Ja[i] > 0 for i in g) / len(g)
        mc = sum(extra[i] for i in g) / len(g) if extra else float("nan")
        print("    %-8s %6d %8.1f %8.1f %8.1f %10.1f" % (b, len(g), pr, pa, pr - pa, mc))



def audit(a):
    """训练语料的覆写分布体检:各池的 cmin/cmed 分布,与电池对照。

    动机(2026-09-01):残余缺口的唯一活变量是 cmed(答案 token 被后文改写的轮数),
    而训练在这一轴上确实买得到(近距离 cmed 41+ 档净买 +13.6pp)。
    要判「该不该专门造高覆写样本」,先看现有训练池里高 cmed 的样本占多少。
    """
    import random
    from transformers import AutoTokenizer
    tk = AutoTokenizer.from_pretrained(a.tokenizer)
    docs = [json.loads(l)["text"] for l in open(a.corpus, encoding="utf-8")]
    BINS = (("0", 0, 1), ("1-2", 1, 3), ("3-10", 3, 11), ("11-40", 11, 41), ("41+", 41, 1 << 30))
    print("%-20s %7s %8s %8s | %s" % ("池", "抽样", "cmed中位", "cmin=0占比",
                                      " ".join("%7s" % b[0] for b in BINS)))
    for path in a.audit.split(","):
        rows = [json.loads(l) for l in open(path, encoding="utf-8")]
        if a.sample and len(rows) > a.sample:
            rows = random.Random(0).sample(rows, a.sample)
        cache, cm, ci, dd = {}, [], [], []
        for r in rows:
            if "anchor" not in r:
                continue
            d = docs[r["doc"]]
            if not d[r["anchor"]:r["anchor"] + r["alen"]].strip():
                continue
            if r["doc"] not in cache:
                e = tk(d, add_special_tokens=False, return_offsets_mapping=True)
                cache[r["doc"]] = (e["input_ids"], e["offset_mapping"])
                if len(cache) > 4000:
                    cache.pop(next(iter(cache)))
            ids, offs = cache[r["doc"]]
            c = cnt_of(ids, offs, r["anchor"], r["anchor"] + r["alen"])
            if not c:
                continue
            g = aggs_of(c); cm.append(g["cmed"]); ci.append(g["cmin"])
            ap_ = len(tk(d[:r["anchor"]], add_special_tokens=False)["input_ids"])
            dd.append(len(ids) - ap_)
        if not cm:
            print("%-20s (无可用条目)" % path.rsplit("/", 1)[-1]); continue
        n = len(cm)
        sh = [100 * sum(1 for v in cm if lo <= v < hi) / n for _, lo, hi in BINS]
        print("%-20s %7d %8.1f %7.0f%% | %s" % (path.rsplit("/", 1)[-1], n,
              statistics.median(cm), 100 * sum(1 for v in ci if v == 0) / n,
              " ".join("%6.1f%%" % x for x in sh)))
        if a.cross:
            DB = (("<2k", 0, 2048), ("2-4k", 2048, 4096), ("4-8k", 4096, 8192),
                  ("8k+", 8192, 1 << 40))
            print("    距离中位 %d | cmed×距离 的样本占比:" % statistics.median(dd))
            print("      %-8s" % "cmed" + "".join("%9s" % d[0] for d in DB))
            for bn, lo, hi in BINS:
                cells = []
                for _, dlo, dhi in DB:
                    k = sum(1 for v, x in zip(cm, dd) if lo <= v < hi and dlo <= x < dhi)
                    cells.append("%8.1f%%" % (100 * k / n))
                print("      %-8s" % bn + "".join(cells))



def ctxscale(a):
    """上下文长度 → 答案 token 的覆写次数(cmed)会右移多少。

    动机(2026-09-01):残余缺口唯一活的自变量是 cmed,而部署目标是 1M 上下文。
    材料只有 38-52k 时 cmed 中位约 10;1M 流里同一个类型的复现次数高一个量级以上,
    cmed 分布整体右移 ⟹ 按斜率 −0.21 折算就是实打实的额外损失。本函数给出这个位移量。

    做法:把电池的**真实答案 token**放进一条真实 1M 流里 —— 该 token 在文档内的
    后续同型次数照算,文档之后那段按该类型在流里的**实测词频**折算,不用任何解析近似。
    """
    import numpy as np
    from transformers import AutoTokenizer
    tk = AutoTokenizer.from_pretrained(a.tokenizer)
    docs = [json.loads(l)["text"] for l in open(a.corpus, encoding="utf-8")]
    rows = [json.loads(l) for l in open(a.battery, encoding="utf-8")]
    used = {r["doc"] for r in rows}
    # 1) 用**非电池文档**拼一条流,统计类型词频(每百万)
    buf, order = [], sorted(range(len(docs)), key=lambda i: -len(docs[i]))
    for i in order:
        if i in used:
            continue
        buf.extend(tk(docs[i], add_special_tokens=False)["input_ids"])
        if len(buf) >= a.ctxscale:
            break
    stream = np.asarray(buf[:a.ctxscale], dtype=np.int64)
    freq = np.bincount(stream, minlength=200000).astype(np.float64)
    per_m = freq * (1e6 / len(stream))          # 每百万 token 的出现次数
    print("[ctxscale] 流 %d token(已排除电池文档),唯一类型 %d"
          % (len(stream), int((freq > 0).sum())))
    # 2) 逐题:文档内实测 + 文档后按词频折算
    cache, base, tps = {}, [], []
    for r in rows:
        d = docs[r["doc"]]
        if not d[r["anchor"]:r["anchor"] + r["alen"]].strip():
            continue
        if r["doc"] not in cache:
            e = tk(d, add_special_tokens=False, return_offsets_mapping=True)
            cache[r["doc"]] = (e["input_ids"], e["offset_mapping"])
        ids, offs = cache[r["doc"]]
        c = cnt_of(ids, offs, r["anchor"], r["anchor"] + r["alen"])
        if not c:
            continue
        seg = seg_of(ids, offs, r["anchor"], r["anchor"] + r["alen"])
        base.append(np.asarray(c, dtype=np.float64))
        tps.append(np.asarray([ids[k] for k in seg], dtype=np.int64))
    print("\n%-12s %10s %10s %12s" % ("上下文长度", "cmed中位", "对数底座右移", "按斜率−0.21折算"))
    ref = None
    for L in [int(x) for x in a.ctxlens.split(",")]:
        med = []
        for c0, tp in zip(base, tps):
            extra = per_m[np.clip(tp, 0, len(per_m) - 1)] * (max(L - 8000, 0) / 1e6)
            med.append(float(np.median(c0 + extra)))
        m = statistics.median(med)
        if ref is None:
            ref = m
        sh = math.log2((1 + m) / (1 + ref))
        print("%-12s %10.1f %10.2f  %12s" % (
            ("%dk" % (L // 1000)) if L < 10 ** 6 else "1M", m, sh,
            "%+.2f logit" % (-0.21 * sh) if ref else "—"))
    print("\n读法:右移一个 log2 单位 = 覆写次数翻倍 = 按 8B 实测斜率多掉 0.21 logit。")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--audit", default="", help="训练池覆写分布体检:逗号分隔的 qpool 路径")
    ap.add_argument("--sample", type=int, default=4000)
    ap.add_argument("--ctxscale", type=int, default=0, help=">0:用该长度的真实流量 cmed 随上下文的右移")
    ap.add_argument("--ctxlens", default="8000,32000,128000,512000,1000000")
    ap.add_argument("--cross", type=int, default=0, help="1=同时给 cmed×距离 交叉占比")
    ap.add_argument("--battery", default="/home/lyy2/qpool_held_big.jsonl")
    ap.add_argument("--corpus", default="/home/lyy2/corpus_clean.jsonl")
    ap.add_argument("--tokenizer", default="/home/lyy2/qwen3_8b")
    ap.add_argument("--ref", default="", help="参照配置 name=path(通常是教师)")
    ap.add_argument("--arm", action="append", default=[], help="name=path,可多次")
    ap.add_argument("--world", type=int, default=4)
    ap.add_argument("--badgold", action="store_true", help="剔除规则判定的坏 gold")
    ap.add_argument("--dupfile", default="", help="anschk 产物:剔除「锚点后存在可用答案副本」的题")
    ap.add_argument("--fit", action="store_true", help="跑联合逻辑回归")
    ap.add_argument("--out", default="", help="逐题指标落盘 jsonl")
    a = ap.parse_args()
    if a.selftest:
        raise SystemExit(0 if selftest() else 1)
    if a.audit:
        raise SystemExit(audit(a))
    if a.ctxscale:
        raise SystemExit(ctxscale(a))
    assert a.ref and a.arm, "非自检模式必须给 --ref 与至少一个 --arm"
    from transformers import AutoTokenizer
    from pte.eval.judge import hit2
    tk = AutoTokenizer.from_pretrained(a.tokenizer)
    docs = [json.loads(l)["text"] for l in open(a.corpus, encoding="utf-8")]
    rows = [json.loads(l) for l in open(a.battery, encoding="utf-8")]

    # 与 rl_verdict 逐条一致的过滤与编号
    imap = []
    for bi, r in enumerate(rows):
        if not docs[r["doc"]][r["anchor"]:r["anchor"] + r["alen"]].strip():
            continue
        if len(tk("\n" + r["q"], add_special_tokens=False)["input_ids"]) > 64:
            continue
        imap.append(bi)
    print("[covband] 电池映射 %d 项" % len(imap))

    cache, cov, dist, agg, ntok = {}, {}, {}, {}, {}
    gocc, edist = {}, {}
    for j, bi in enumerate(imap):
        r = rows[bi]
        if r["doc"] not in cache:
            e = tk(docs[r["doc"]], add_special_tokens=False, return_offsets_mapping=True)
            cache[r["doc"]] = (e["input_ids"], e["offset_mapping"])
        ids, offs = cache[r["doc"]]
        c = cnt_of(ids, offs, r["anchor"], r["anchor"] + r["alen"])
        if not c:
            continue
        cov[j] = sum(1 for v in c if v > 0) / len(c)
        agg[j] = aggs_of(c)
        ntok[j] = len(c)
        ap_ = len(tk(docs[r["doc"]][:r["anchor"]], add_special_tokens=False)["input_ids"])
        dist[j] = len(ids) - ap_
        # 数据卫生 + 混淆控制:gold 串本身在原文里出现几次、是否在锚点之后还出现
        gt = docs[r["doc"]][r["anchor"]:r["anchor"] + r["alen"]]
        lastp = docs[r["doc"]].rfind(gt)
        gocc[j] = docs[r["doc"]].count(gt)
        edist[j] = dist[j] if lastp <= r["anchor"] else len(ids) - len(
            tk(docs[r["doc"]][:lastp], add_special_tokens=False)["input_ids"])

    rname, rpath = a.ref.split("=", 1)
    ref = load_arm(rpath, a.world)
    arms = [(s.split("=", 1)[0], load_arm(s.split("=", 1)[1], a.world)) for s in a.arm]

    bad = set()
    if a.badgold:
        from pte.data.battery import badgold_reason
        for j, bi in enumerate(imap):
            g = ref.get(j, {}).get("gold", "")
            if g and badgold_reason(rows[bi]["q"], g):
                bad.add(j)
        print("[covband] 规则剔坏 gold %d 条" % len(bad))

    if a.dupfile:
        # 🚨只剔**经 anschk 验证后处也能答出**的题;仅仅是同串重现不算污染
        # (用户 2026-09-01:「重点不是同串,而是这个串到底是不是答案」)。
        vb = {}
        for l in open(a.dupfile, encoding="utf-8"):
            r = json.loads(l)
            vb.setdefault(r["i"], {})[r["arm"]] = r["hit"]
        dup_bi = {bi for bi, v in vb.items() if v.get("anchor") == 1 and v.get("later") == 1}
        pos = {bi: j for j, bi in enumerate(imap)}
        bad |= {pos[bi] for bi in dup_bi if bi in pos}
        print("[covband] 剔除已验证的可用答案副本 %d 条(同串重现共 %d 条)"
              % (len(dup_bi), len(vb)))

    Jr = {i: hit2(x["gold"], x["text"])[0] for i, x in ref.items()}
    print("\n口径:刷新次数 = 答案段每个 token 的类型在其后出现的次数(=被迫再概括的轮数);"
          "\n      cmin/cmed/cmax 为逐题聚合;比例口径 <100% ⟺ cmin==0。距离 = 锚点到文档尾。")
    for nm, arm in arms:
        Ja = {i: hit2(x["gold"], x["text"])[0] for i, x in arm.items()}
        common = [i for i in cov if i in Jr and i in Ja and Jr[i] >= 0 and Ja[i] >= 0
                  and i not in bad]
        print("\n=== %s vs %s   共同判定 %d 条" % (nm, rname, len(common)))

        print("  [A] 距离分档:")
        _tab(common, Jr, Ja, "dist", DIST_BANDS, rname, nm, dist, agg and
             {i: agg[i]["cmin"] for i in cov})
        print("  [B] 刷新比例分档(旧口径):")
        _tab(common, Jr, Ja, "cov", COV_BANDS, rname, nm, cov,
             {i: agg[i]["cmin"] for i in cov})
        for k in AGGS:
            print("  [C] 刷新次数分档 (%s):" % k)
            _tab(common, Jr, Ja, k, CNT_BANDS, rname, nm, {i: agg[i][k] for i in cov},
                 {i: agg[i][k] for i in cov})

        print("  [D] 答对/答错 的刷新次数分布(两配置各自条件化;%s 是对照):" % rname)
        print("    %-8s %-9s %6s %8s %8s %8s" % ("配置", "指标", "n", "答对中位", "答错中位", "MWU z"))
        for cf, J in ((nm, Ja), (rname, Jr)):
            for k in AGGS:
                w = [agg[i][k] for i in common if J[i] > 0]
                l = [agg[i][k] for i in common if J[i] <= 0]
                if len(w) < 3 or len(l) < 3:
                    continue
                print("    %-8s %-9s %6d %8.1f %8.1f %8.2f" %
                      (cf, k, len(common), statistics.median(w), statistics.median(l),
                       mwu_z(l, w)))

        print("  [E] cmin × 距离 的缺口(括号内 n):")
        print("    %-8s" % "cmin" + "".join("%14s" % d[0] for d in XBANDS))
        for b, lo, hi in CNT_BANDS:
            cells = []
            for d, dlo, dhi in XBANDS:
                g = [i for i in common if lo <= agg[i]["cmin"] < hi and dlo <= dist[i] < dhi]
                if len(g) < 5:
                    cells.append("%14s" % ("n=%d" % len(g)))
                    continue
                pr = 100 * sum(Jr[i] > 0 for i in g) / len(g)
                pa = 100 * sum(Ja[i] > 0 for i in g) / len(g)
                cells.append("%9.1f(%3d)" % (pr - pa, len(g)))
            print("    %-8s" % b + "".join(cells))

        if a.fit:
            for k in ("cmin", "cmax", "cmed"):
                fit_report(common, Jr, Ja, dist, agg, rname, nm, k)
            shape_compare(common, Jr, Ja, dist, agg, rname, nm, "cmin")
            shape_compare(common, Jr, Ja, dist, agg, rname, nm, "cmed")

        if a.out:
            _op = a.out if len(arms) == 1 else a.out.replace(".jsonl", ".%s.jsonl" % nm)
            with open(_op, "w", encoding="utf-8") as f:
                for i in common:
                    f.write(json.dumps({"i": i, "dist": dist[i], "cov": cov[i],
                                        "ntok": ntok[i], "gocc": gocc[i], "edist": edist[i], **agg[i],
                                        "ref": int(Jr[i] > 0), "arm": int(Ja[i] > 0)}) + "\n")
            print("  [落盘] %s" % _op)
    print("\nCOVBAND_DONE")


if __name__ == "__main__":
    main()
