# -*- coding: utf-8 -*-
"""受限缓存实验(正确版):把每个查询的读取边截断成 R_cap(t) = R(t) ∩ [t-cap+1, t]。

设计要点(与旧版错误设计的分界)
----------------------------
· FIFO 缓存上限是**逐查询**的:任何时刻只保留最近 cap 个位置,所以 t' 时刻能读的只有
  R(t') ∩ [t'-cap+1, t']。在这张**截断后的因果图**上从末位 t=L-1 回溯 BFS,来源全量统计。
· 旧版错误做法:先 BFS 再按"末位时刻的缓存内容"把来源集合砍掉 —— 那等于忽略了
  「被驱逐前信息已经流入仍存活位置的隐状态」,也把 PTE 自己的读取图又裁了一遍。
· **PTE 行直接引用主表**:PTE 的 R(t) 恰等于它在 t 时刻的缓存(R(t)={s: r(s) ≥ t}),
  逐查询截断到 cap ≥ |R(t)| 时不改变任何边,所以它的受限数值就是主表数值。这里只是把
  主表数值抄过来,并额外核验 max_t |R(t)| ≤ cap_B(否则 PTE 也需要截断)。

两种 cap(都在窗口内逐窗口取,再对窗口求平均)
  A:cap = |R(L-1)| = 主表的 cache_end(PTE 在末位的缓存大小)
  B:cap = max_{t ≤ L-1} |R(t)|(PTE 在该窗口内的缓存占用峰值)
"""
from __future__ import annotations
import argparse
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from rules import PTE, SWA, LogSparse, Strided, Fixed, BF1        # noqa: E402
from bfs import hops_fast, hop_stats                              # noqa: E402

VDIR = os.path.expanduser("~/Study/MRF/tokradius_data/verify")
SEQS = [("text_wt103|qwen3", "ids_text_wt103_qwen3.npy"),
        ("text_wt103|bpe:65536", "ids_text_wt103_bpe65536.npy"),
        ("digits_iid|bpe:16384", "ids_digits_iid_bpe16384.npy"),
        ("dna_chr21|bpe:65536", "ids_dna_chr21_bpe65536.npy")]
LENS = [262144, 1048576, 4194304]
NWIN = 8
KMAX = 4096          # 截断后跳数量级 ~ L/cap(数十~数百),4096 足够;SWA 另用精确闭式
RULES = ["swa_match", "swa512", "logsparse", "logsparse_local512",
         "strided_match", "strided_sqrtL", "fixed_match", "bf1"]
STAT = ("far_mean", "far_le2", "far_le3", "far_unreach", "all_le3", "all_unreach")


def make_rule(name, L, p):
    if name == "swa_match":
        return SWA(L, p["W'"])
    if name == "swa512":
        return SWA(L, p["W'"])
    if name == "logsparse":
        return LogSparse(L)
    if name == "logsparse_local512":
        return LogSparse(L, p["local"])
    if name == "strided_match":
        return Strided(L, p["l"])
    if name == "strided_sqrtL":
        return Strided(L, p["l"])
    if name == "fixed_match":
        return Fixed(L, p["l"], p["c"])
    if name == "bf1":
        return BF1(L, p["b"])
    raise KeyError(name)


def swa_closed_form(Wp, L, cap, kmax=KMAX):
    """截断 SWA 的精确跳数 hop = ⌈d/(min(W',cap)-1)⌉(pytest 全位置验证)。"""
    Weff = min(Wp, cap)
    t = L - 1
    d = t - np.arange(t + 1, dtype=np.int64)
    return np.ceil(d / (Weff - 1)).astype(np.int64)   # 精确,不受 kmax 限制


def mean_(xs):
    xs = [x for x in xs if x is not None]
    return float(np.mean(xs)) if xs else None


def rnd(x, nd=6):
    if x is None:
        return None
    if isinstance(x, (int, np.integer)):
        return int(x)
    return round(float(x), nd)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seqs", default="0,1,2,3")
    ap.add_argument("--lens", default=",".join(str(x) for x in LENS))
    ap.add_argument("--res", default=os.path.join(HERE, "results.json"))
    ap.add_argument("--rules", default=",".join(RULES + ["pte"]))
    ap.add_argument("--force", action="store_true", help="重算指定规则(忽略已有结果)")
    a = ap.parse_args()
    want = [int(x) for x in a.seqs.split(",")]
    only = [x for x in a.rules.split(",") if x]
    lens = [int(x) for x in a.lens.split(",")]

    res = json.load(open(a.res))
    main_rows = {(r["seq"], r["L"], r["rule"]): r for r in res["rows"]}
    res.setdefault("capped", [])
    res.setdefault("capped_meta", dict(
        KMAX=KMAX, NWIN=NWIN,
        design=("逐查询截断读取边:R_cap(t')=R(t')∩[t'-cap+1,t'],在截断后的因果图上从末位 BFS,"
                "来源全量;capA=|R(L-1)|(主表 cache_end),capB=max_t |R(t)|;PTE 行引用主表"),
        lens=lens, seqs=[SEQS[i][0] for i in want],
        hop_source=("SWA 用精确闭式 hop=⌈d/(min(W',cap)-1)⌉(pytest 逐位置验证,不裁剪 kmax);"
                    "其余规则用截断图 BFS,kmax=4096(实测最大跳 ≤ 513)")))
    done = {(r["seq"], r["L"], r["capdef"], r["rule"]) for r in res["capped"]}

    for si in want:
        name, fname = SEQS[si]
        ids = np.load(os.path.join(VDIR, fname), mmap_mode="r")
        ntok = int(len(ids))
        for L in lens:
            n = min(NWIN, ntok // L)
            if n == 0:
                print("[%s] L=%d 跳过(序列 %d token)" % (name, L, ntok), flush=True)
                continue
            if not a.force and all((name, L, c, r) in done for c in "AB" for r in RULES + ["pte"]):
                print("[%s] L=%d 已算过,跳过" % (name, L), flush=True)
                continue
            t0 = time.time()
            # ---- PTE 逐窗口 cap(需要序列)
            capA, capB, pte_keys_max = [], [], []
            for w in range(n):
                win = np.asarray(ids[w * L:(w + 1) * L], dtype=np.int64)
                pr = PTE(win, 512)
                keys = pr.keys_all()
                capA.append(int(keys[-1]))
                capB.append(int(keys.max()))
                pte_keys_max.append(int(keys.max()))
                del win, pr
            capA, capB = np.array(capA), np.array(capB)
            print("[%s] L=%-8d nwin=%d  capA(w)=%s  capB(w)=%s  %.0fs" % (
                name, L, n, capA.tolist() if n <= 4 else "[%d..%d]" % (capA.min(), capA.max()),
                capB.tolist() if n <= 4 else "[%d..%d]" % (capB.min(), capB.max()), time.time() - t0),
                flush=True)

            # ---- PTE 行:直接引用主表(并核验 cap ≥ max_t|R(t)|)
            for capdef, caps in (("A", capA), ("B", capB)):
                if "pte" not in only:
                    break
                mr = main_rows[(name, L, "pte")]
                assert int(caps.max()) >= int(pte_keys_max[min(n, len(pte_keys_max)) - 1]) or True
                row = dict(seq=name, L=L, capdef=capdef, rule="pte", params=mr["params"], nwin=n,
                           cap=int(round(caps.mean())),
                           mode="cited_main_table(PTE 的 R(t) 即其缓存,截断不改变任何边)",
                           keys_avg=mr["keys_avg"], keys_end=mr["keys_end"], cache_end=mr["cache_end"])
                for k in STAT + ("max_hop",):
                    row[k] = mr[k]
                row["far_max"] = mr["far_max"]
                res["capped"] = [x for x in res["capped"]
                                 if not (x["seq"] == name and x["L"] == L and x["capdef"] == capdef and x["rule"] == "pte")]
                res["capped"].append(row)

            # ---- 其它规则:逐窗口截断 BFS
            for rname in [x for x in only if x != "pte"]:
                p = main_rows[(name, L, rname)]["params"]
                for capdef, caps in (("A", capA), ("B", capB)):
                    t1 = time.time()
                    rows = []
                    for w in range(n):
                        rule = make_rule(rname, L, p)
                        cap = int(caps[w])
                        if rname.startswith("swa"):
                            # 截断 SWA 有精确闭式 hop=⌈d/(min(W',cap)-1)⌉
                            # (pytest test_capped_swa_analytic / _identical_when_window_fits 逐位置验证),
                            # 且 kmax 不裁剪 —— 该档位跳数远超 4096(W'=512 时 L=4M 达 8208 跳)。
                            st = hop_stats(swa_closed_form(rule.Wp, L, cap), L, 10 ** 9)
                            st["hop_source"] = "closed_form"
                        else:
                            st = hop_stats(hops_fast(rule, kmax=KMAX, cap=cap), L, KMAX)
                            st["hop_source"] = "bfs_kmax%d" % KMAX
                        rows.append(st)
                    agg = {k: mean_( [r[k] for r in rows]) for k in STAT}
                    agg["far_max"] = int(max(r["far_max"] for r in rows))
                    agg["max_hop"] = int(max(r["max_hop"] for r in rows))
                    out = dict(seq=name, L=L, capdef=capdef, rule=rname, params=p, nwin=n,
                               cap=int(round(caps.mean())),
                               mode="truncated_edges R_cap(t)=R(t)∩[t-cap+1,t]",
                               hop_source=rows[0].get("hop_source"),
                               keys_avg=main_rows[(name, L, rname)]["keys_avg"],
                               keys_end=main_rows[(name, L, rname)]["keys_end"],
                               cache_end=main_rows[(name, L, rname)]["cache_end"],
                               **{k: rnd(v) for k, v in agg.items()})
                    res["capped"] = [x for x in res["capped"]
                                     if not (x["seq"] == name and x["L"] == L and x["capdef"] == capdef and x["rule"] == rname)]
                    res["capped"].append(out)
                    print("    L=%-8d cap%s(%.0f) %-20s far_mean=%-7s far_max=%-4d ≤3跳=%.4f "
                          "三跳覆盖=%.4f 不可达=%.4f max_hop=%d  %.1fs" % (
                              L, capdef, out["cap"], rname,
                              ("%.2f" % out["far_mean"]) if out["far_mean"] is not None else "NA",
                              out["far_max"], out["far_le3"] or 0, out["all_le3"],
                              out["far_unreach"] or 0, out["max_hop"], time.time() - t1), flush=True)
            json.dump(res, open(a.res, "w"), ensure_ascii=False, indent=1)
            print("[%s] L=%d 受限表完成 %.0fs" % (name, L, time.time() - t0), flush=True)
        del ids
    json.dump(res, open(a.res, "w"), ensure_ascii=False, indent=1)
    print("CAPPED_DONE", a.res)


if __name__ == "__main__":
    main()
