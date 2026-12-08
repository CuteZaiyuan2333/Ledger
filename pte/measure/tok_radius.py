# -*- coding: utf-8 -*-
"""分词器 → PTE 读取图半径:同一份数据换分词(逐符号 / 在本域上训练的 BPE,V 逐档),量图结构。

量的东西(W 默认 512,可见性与 graph.py 同一定义 r(s)=max(n(s), s+W)):
  - V_t(L):长度 L 的序列里出现过的类型数;keys(L):查询 t=L-1 一跳可见的键数(= 窗口 + 活跃类型)
  - hop ≤k 的来源占比(k=1..4)、远端来源(距离 ≥ L/2)的平均 / 最大跳数(kmax 内不可达单列)
  - 理论对照:两跳失败率预测 Π_{u=0..W}(1-S(d-u))·(1-S(d)),S(g)=P(复现间隔>g) 由整条流的间隔分布估计
    (只用 s+L 仍在流内的位置,无删失);对远端 d∈(L/2,L) 取平均,与实测「远端需要 >2 跳」占比对照
用法(Mac):
  PYTHONPATH=PTE ~/miniconda3/bin/python PTE/pte/measure/tok_radius.py --data DIR --out OUT.json
"""
from __future__ import annotations
import argparse, gzip, json, os, random, time
import numpy as np
from pte.measure.graph import r_of, hops_at, next_occ

W_DEFAULT = 512


def load_corpora(data, max_chars):
    out = {}
    p = os.path.join(data, "chr21.fa.gz")
    if os.path.exists(p):
        with gzip.open(p, "rt") as f:
            s = "".join(l.strip() for l in f if not l.startswith(">")).upper().replace("N", "")
        out["dna_chr21"] = (s[:max_chars], "nopre")
    p = os.path.join(data, "ecoli.fa")
    if os.path.exists(p):
        with open(p) as f:
            s = "".join(l.strip() for l in f if not l.startswith(">")).upper()
        out["dna_ecoli"] = (s[:max_chars], "nopre")
    rng = random.Random(0)
    out["digits_iid"] = ("".join(rng.choice("0123456789") for _ in range(min(max_chars, 12_000_000))), "nopre")
    # 高频数字日志:3 通道随机游走,4 位小数,逗号分隔
    nr = np.random.default_rng(0)
    rows = np.cumsum(nr.normal(0, 0.01, size=(400_000, 3)), axis=0) + nr.normal(0, 1, size=3)
    out["numlog"] = ("".join("%.4f,%.4f,%.4f\n" % tuple(r) for r in rows)[:max_chars], "nopre")
    p = os.path.join(data, "wikitext2_train.txt")
    if os.path.exists(p):
        out["text_wiki"] = (open(p, encoding="utf-8").read()[:max_chars], "bytelevel")
    return out


def chunks(s, n=10_000):
    return [s[i:i + n] for i in range(0, len(s), n)]


def tokenize(s_train, s_eval, scheme, kind):
    if scheme == "char":
        if kind == "bytelevel":
            return np.frombuffer(s_eval.encode("utf-8"), dtype=np.uint8).astype(np.int64)
        alpha = {c: i for i, c in enumerate(sorted(set(s_eval)))}
        return np.array([alpha[c] for c in s_eval], dtype=np.int64)
    from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders
    V = int(scheme.split(":")[1])
    tok = Tokenizer(models.BPE())
    if kind == "bytelevel":
        tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        alpha = pre_tokenizers.ByteLevel.alphabet()
    else:
        alpha = sorted(set(s_train))
    tr = trainers.BpeTrainer(vocab_size=V, initial_alphabet=alpha, show_progress=False, min_frequency=2)
    tok.train_from_iterator(chunks(s_train), trainer=tr)
    ids = [e.ids for e in tok.encode_batch(chunks(s_eval))]
    return np.fromiter((i for c in ids for i in c), dtype=np.int64), tok.get_vocab_size()


def distinct_curve(ids, pts):
    seen = set(); out = {}; j = 0
    pts = sorted(pts)
    for t, v in enumerate(ids, 1):
        seen.add(int(v))
        while j < len(pts) and pts[j] == t:
            out[t] = len(seen); j += 1
        if j == len(pts):
            break
    return out


def survival(gaps_ok, L):
    """S[g] = P(gap > g), g=0..L。"""
    g = np.sort(gaps_ok)
    return 1.0 - np.searchsorted(g, np.arange(L + 1), side="right") / len(g)


def pred_fail2(S, gaps_ok, L, W, seed=0):
    """独立近似下的两跳失败率:源 s 的首跳区间 [s, s+max(g,W)](g<d 时),其中每个中继 m 独立地以 S(t-m) 直达 t。
    P(fail|d) = E_g[ 1{g<d} · Π_{u=1..max(g,W)} (1-S(d-u)) ]。对远端 d∈(L/2,L) 取平均。"""
    cs = np.concatenate([[0.0], np.cumsum(-np.log(np.clip(1 - S, 1e-300, 1)))])   # cs[k] = Σ_{j<k} -log(1-S[j])
    rng = np.random.default_rng(seed)
    g = rng.choice(gaps_ok, size=min(len(gaps_ok), 50_000), replace=False)
    d = np.linspace(L // 2 + 1, L - 1, 64).astype(np.int64)[:, None]
    m = np.minimum(np.maximum(g[None, :], W), d)
    f = np.where(g[None, :] < d, np.exp(-(cs[d] - cs[d - m])), 0.0)
    return float(f.mean())


def t_cc(ids):
    """饱和区每跳推进量的预测:T 满足 Σ_v exp(-p_v T) = 1(期望缺席类型数降到 1;均匀词表时 = V ln V)。"""
    p = np.bincount(ids).astype(np.float64); p = p[p > 0] / len(ids)
    lo, hi = 1.0, 1e12
    for _ in range(200):
        mid = (lo * hi) ** 0.5
        lo, hi = (mid, hi) if np.exp(-p * mid).sum() > 1 else (lo, mid)
    return float(lo)


def measure(ids, L, W, nwin, kmax, gaps=None):
    """在 nwin 个互不重叠、各自从 0 起算的长度 L 窗口上量查询 t=L-1 的跳数分布。"""
    res = []
    pf2 = None
    if gaps is not None:
        N = len(ids)
        ok = gaps[: max(N - L, 0)]
        if len(ok):
            okc = np.minimum(ok, L + 1)
            pf2 = pred_fail2(survival(okc, L), okc, L, W)
    starts = [i * L for i in range(min(nwin, len(ids) // L))]
    for st in starts:
        seq = ids[st:st + L]
        r = r_of(seq, W)
        t = L - 1
        hop = hops_at(r, t, kmax=kmax)[:t]                      # 源 s<t
        far = hop[: t - L // 2]                                  # 距离 > L/2
        pred2 = pf2
        farR = far[far > 0]
        res.append(dict(
            Vt=len(np.unique(seq)), keys=int((r[: t + 1] >= t).sum()),
            le=[float(((hop > 0) & (hop <= k)).mean()) for k in (1, 2, 3, 4)],
            far_unreach=float((far < 0).mean()),
            far_mean=float(farR.mean()) if len(farR) else None,
            far_max=int(far.max()), pred_fail2=pred2,
            emp_fail2_far=float(((far < 0) | (far > 2)).mean())))
    agg = {}
    for k in res[0]:
        vals = [x[k] for x in res]
        if isinstance(vals[0], list):
            agg[k] = [round(float(np.mean([v[i] for v in vals])), 5) for i in range(len(vals[0]))]
        elif any(v is None for v in vals):
            agg[k] = None
        else:
            agg[k] = round(float(np.mean(vals)), 5)
    agg["nwin"] = len(res)
    return agg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--W", type=int, default=W_DEFAULT)
    ap.add_argument("--schemes", default="char,bpe:256,bpe:1024,bpe:4096,bpe:16384,bpe:65536")
    ap.add_argument("--lens", default="8192,65536,1048576")
    ap.add_argument("--nwin", type=int, default=3)
    ap.add_argument("--kmax", type=int, default=4096)
    ap.add_argument("--max_chars", type=int, default=24_000_000)
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    corp = load_corpora(a.data, a.max_chars)
    if a.only:
        corp = {k: v for k, v in corp.items() if k in a.only.split(",")}
    lens = [int(x) for x in a.lens.split(",")]
    out = json.load(open(a.out)) if os.path.exists(a.out) else {}
    for name, (s, kind) in corp.items():
        cut = int(len(s) * 0.5)
        s_tr, s_ev = s[:cut], s[cut:]
        for sc in a.schemes.split(","):
            key = "%s|%s|W%d" % (name, sc, a.W)
            if key in out:
                continue
            t0 = time.time()
            got = tokenize(s_tr, s_ev, sc, kind)
            ids, V = (got, int(len(np.unique(got)))) if sc == "char" else got
            gaps = next_occ(ids) - np.arange(len(ids), dtype=np.int64)
            row = dict(V=V, n_tokens=int(len(ids)), chars_per_tok=round(len(s_ev) / len(ids), 3), L={},
                       T_cc=round(t_cc(ids), 1),
                       D={str(k): v for k, v in distinct_curve(ids, [2 ** e for e in range(4, 24) if 2 ** e <= len(ids)]).items()})
            for L in lens:
                if len(ids) >= L:
                    row["L"][str(L)] = measure(ids, L, a.W, a.nwin, a.kmax, gaps)
            row["sec"] = round(time.time() - t0, 1)
            out[key] = row
            json.dump(out, open(a.out, "w"), ensure_ascii=False, indent=1)
            for L, m in row["L"].items():
                print("%-11s %-10s V=%-6d c/t=%-5.2f L=%-8s Vt=%-6d keys=%-6d le1..4=%s far_mean=%s far_max=%d unreach=%.3f fail2 pred=%.3f emp=%.3f" % (
                    name, sc, V, row["chars_per_tok"], L, m["Vt"], m["keys"], m["le"], m["far_mean"], m["far_max"],
                    m["far_unreach"], m["pred_fail2"], m["emp_fail2_far"]), flush=True)


if __name__ == "__main__":
    main()
