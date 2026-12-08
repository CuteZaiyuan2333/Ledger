# -*- coding: utf-8 -*-
"""稀疏读取规则对比测量(纯 CPU, numpy)。

受限缓存实验不在这里:见 capped.py(旧版在 measure.py 里按"末位一次性砍来源集合"做过,
那是错误设计,已在 2026-11 移除并记入 REPORT 偏差说明)。

用法:
  /usr/bin/time -l python3 measure.py                     # 全量
  /usr/bin/time -l python3 measure.py --seqs 0 --lens 65536,262144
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
from rules import (PTE, SWA, LogSparse, Strided, Fixed, BF1, fit_param,   # noqa: E402
                   _keys_avg_swa, _keys_avg_strided, _keys_avg_fixed)
from bfs import hops_fast, hop_stats                                     # noqa: E402

VDIR = os.path.expanduser("~/Study/MRF/tokradius_data/verify")
SEQS = [("text_wt103|qwen3", "ids_text_wt103_qwen3.npy"),
        ("text_wt103|bpe:65536", "ids_text_wt103_bpe65536.npy"),
        ("digits_iid|bpe:16384", "ids_digits_iid_bpe16384.npy"),
        ("dna_chr21|bpe:65536", "ids_dna_chr21_bpe65536.npy")]
LENS = [65536, 262144, 1048576, 4194304]
KMAX = 64          # 与 tok_verify.KMAX 一致
NWIN = 8           # 与 tok_verify 一致:min(8, len(ids)//L)
W_PTE = 512
C_FIXED = 32       # sparse_transformer.txt: c ∈ {8,16,32} 推荐;ImageNet 用 c=32(L228-231, L467)


# ---------------------------------------------------------------- 工具
def mean_(xs):
    xs = [x for x in xs if x is not None]
    return float(np.mean(xs)) if xs else None


def rnd(x, nd=6):
    if x is None:
        return None
    if isinstance(x, (list, tuple)):
        return [int(v) if isinstance(v, (int, np.integer)) else (None if v is None else round(float(v), nd)) for v in x]
    if isinstance(x, (int, np.integer)):
        return int(x)
    return round(float(x), nd)


def swa_peak_stats(Wp, L, kmax=KMAX):
    """SWA 精确闭式跳数 hop = ⌈d/(W'-1)⌉(pytest 全位置验证),用于超出 kmax 的档位。"""
    t = L - 1
    d = t - np.arange(t + 1, dtype=np.int64)
    hop = np.full(t + 1, -1, dtype=np.int64)
    if Wp > 1:
        hop = np.ceil(d / (Wp - 1)).astype(np.int64)
        hop[hop > kmax] = -1
    else:
        hop = np.full(t + 1, -1, dtype=np.int64)
        hop[t] = 0
    return hop_stats(hop, L)


def pte_window_metrics(ids_win, L):
    """PTE(W=512) 单窗口:键数、cache、跳数(与 tok_verify.window 同口径)。"""
    rule = PTE(ids_win, W_PTE)
    keys = rule.keys_all()
    hop = hops_fast(rule, kmax=KMAX)
    st = hop_stats(hop, L)
    cap = rule.cache_end()
    out = dict(rule="pte", params=rule.params, Vt=int(len(np.unique(ids_win))),
               keys_avg=float(keys.mean()), keys_end=int(keys[-1]),
               cache_end=int(cap), cache_ratio=float(cap) / L, **st)
    return out, None, float(keys.mean()), int(cap)


def rule_window_metrics(rule, L):
    keys = rule.keys_all()
    hop = hops_fast(rule, kmax=KMAX)
    st = hop_stats(hop, L)
    out = dict(rule=rule.name, params=rule.params, keys_avg=float(keys.mean()),
               keys_end=int(keys[-1]), cache_end=int(rule.cache_end()),
               cache_ratio=float(rule.cache_end()) / L, **st)
    return out, None



AGG_FIELDS = ("keys_avg", "keys_end", "cache_end", "cache_ratio", "far_mean", "far_le2", "far_le3",
              "far_gt2", "far_gt3", "far_gt12", "far_unreach", "all_le3", "all_unreach")


def aggregate(rows, rname, name, L, n, K, cap):
    agg = {f: mean_([r[f] for r in rows]) for f in AGG_FIELDS}
    agg["far_max"] = int(max(r["far_max"] for r in rows))
    agg["max_hop"] = int(max(r["max_hop"] for r in rows))
    agg["far_max_per_window"] = [r["far_max"] for r in rows]
    out = dict(seq=name, L=L, rule=rname, params=rows[0]["params"], nwin=n, K=K, cap=cap,
               **{k: rnd(v) for k, v in agg.items()})
    return out

# ---------------------------------------------------------------- 主流程
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seqs", default="0,1,2,3")
    ap.add_argument("--lens", default=",".join(str(x) for x in LENS))
    ap.add_argument("--out", default=os.path.join(HERE, "results.json"))
    ap.add_argument("--no-crosscheck", action="store_true")
    a = ap.parse_args()
    want_seqs = [int(x) for x in a.seqs.split(",")]
    lens = [int(x) for x in a.lens.split(",")]

    ref = json.load(open(os.path.join(VDIR, "verify.json")))
    res = {}
    if os.path.exists(a.out):
        res = json.load(open(a.out))
    res.setdefault("meta", dict(W_PTE=W_PTE, KMAX=KMAX, NWIN=NWIN, C_FIXED=C_FIXED,
                                lens=lens, seqs=[SEQS[i][0] for i in want_seqs],
                                code_commit="rulecmp v1"))
    res.setdefault("rows", [])
    res.setdefault("reconcile", {})
    res.setdefault("crosscheck", {})
    done = {(r["seq"], r["L"], r["rule"]) for r in res["rows"]}

    for si in want_seqs:
        name, fname = SEQS[si]
        path = os.path.join(VDIR, fname)
        ids = np.load(path, mmap_mode="r")
        ntok = int(len(ids))
        for L in lens:
            n = min(NWIN, ntok // L)
            if n == 0:
                print("[%s] L=%d 跳过(序列只有 %d token)" % (name, L, ntok), flush=True)
                continue
            if any((name, L, r) in done for r in ("pte",)):
                print("[%s] L=%d 已有结果,跳过" % (name, L), flush=True)
                continue
            t0 = time.time()
            # ---- pass 1: PTE(需要序列数据)
            pte_rows, pte_caps = [], []
            kavg, caps = [], []
            cross = {}
            for w in range(n):
                win = np.asarray(ids[w * L:(w + 1) * L], dtype=np.int64)
                if w == 0 and not a.no_crosscheck:
                    sys.path.insert(0, os.path.expanduser("~/Study/MRF/MathBrain-release/PTE"))
                    from pte.measure.graph import next_occ, r_of, hops_at
                    if L <= 262144:
                        assert np.array_equal(next_occ(win), __import__("rules").next_occ_np(win)), \
                            "next_occ 不一致 L=%d" % L
                        cross["next_occ_L%d" % L] = "OK"
                    rule0 = PTE(win, W_PTE)
                    rr = r_of(win, W_PTE)
                    assert np.array_equal(rule0.r, rr), "r_of 不一致"
                    h_ref = hops_at(rr, L - 1, kmax=KMAX).astype(np.int64)
                    h_mine = hops_fast(rule0, kmax=KMAX).astype(np.int64)
                    assert np.array_equal(h_ref, h_mine), "hops 不一致 L=%d" % L
                    cross["r_of+hops_at_L%d" % L] = "OK"
                row, caprow, ka, cp = pte_window_metrics(win, L)
                pte_rows.append(row)
                pte_caps.append(caprow)
                kavg.append(ka)
                caps.append(cp)
                del win
            K = float(np.mean(kavg))
            cap_mean = int(round(np.mean(caps)))
            res["crosscheck"][name] = cross

            # ---- 对账(PTE vs verify.json)
            v = ref[name]["L"][str(L)]
            mine = dict(Vt=round(float(np.mean([r["Vt"] for r in pte_rows])), 5), keys=round(float(np.mean([r["keys_end"] for r in pte_rows])), 5),
                        unreach=round(mean_([r["far_unreach"] for r in pte_rows]), 5),
                        mean=round(mean_([r["far_mean"] for r in pte_rows]), 5),
                        gt2=round(mean_([r["far_gt2"] for r in pte_rows]), 5),
                        gt3=round(mean_([r["far_gt3"] for r in pte_rows]), 5),
                        gt12=round(mean_([r["far_gt12"] for r in pte_rows]), 5),
                        max=int(max(r["far_max"] for r in pte_rows)))
            ok = {}
            for f in ("keys", "unreach", "mean", "gt2", "gt3", "gt12", "max"):
                ok[f] = bool(abs(float(mine[f]) - float(v[f])) <= 1e-5)
            rec = dict(mine=mine, ref={f: v[f] for f in mine}, ok=ok,
                       all_ok=all(ok.values()), nwin=int(v["nwin"]), nwin_mine=n)
            res["reconcile"]["%s|%d" % (name, L)] = rec
            print("[%s] L=%-8d nwin=%d  PTE 对账 %s  (keys %.1f/%.1f mean %.5f/%.5f max %d/%d)  %.0fs"
                  % (name, L, n, "PASS" if rec["all_ok"] else "FAIL " + str(ok),
                     mine["keys"], v["keys"], mine["mean"], v["mean"], mine["max"], v["max"],
                     time.time() - t0), flush=True)
            out = aggregate(pte_rows, "pte", name, L, n, K, cap_mean)
            res["rows"] = [x for x in res["rows"] if not (x["seq"] == name and x["L"] == L and x["rule"] == "pte")]
            res["rows"].append(out)
            res.setdefault("pte_windows", {})["%s|%d" % (name, L)] = [
                {k: rnd(v) for k, v in r_.items() if k in
                 ("Vt", "keys_avg", "keys_end", "cache_end", "far_mean", "far_max", "far_le2",
                  "far_le3", "far_unreach", "all_le3", "max_hop")} for r_ in pte_rows]
            print("    %-18s keys_avg=%-10.1f keys_end=%-8d cache_end=%-8d far_mean=%.4f far_max=%d ≤3跳=%.4f"
                  " unreach=%.4f" % ("pte", out["keys_avg"], out["keys_end"], out["cache_end"],
                                     out["far_mean"], out["far_max"], out["far_le3"], out["far_unreach"]), flush=True)

            # ---- 参数拟合(以 PTE 同长度的平均键数为目标)
            Wp = fit_param(_keys_avg_swa, K, 1, L, L)[0]
            l_str = fit_param(_keys_avg_strided, K, 1, L, L)[0]
            lo_fix = max(1, int(math.sqrt(C_FIXED * L)))
            l_fix = fit_param(lambda LL, p: _keys_avg_fixed(LL, p, C_FIXED), K, lo_fix, L, L)[0]
            l_sqrt = int(math.ceil(math.sqrt(L)))
            params = dict(K=K, cap=cap_mean, swa_match=Wp, strided_match=l_str,
                          fixed_match=l_fix, fixed_l_lo=lo_fix, strided_sqrtL=l_sqrt)
            print("    拟合参数 K=%.1f → W'=%d  l_strided=%d  l_fixed=%d (c=%d)  l=⌈√L⌉=%d  目标cache=%d"
                  % (K, Wp, l_str, l_fix, C_FIXED, l_sqrt, cap_mean), flush=True)

            factories = [
                ("swa_match", lambda L: SWA(L, Wp)),
                ("swa512", lambda L: SWA(L, 512)),
                ("logsparse", lambda L: LogSparse(L)),
                ("logsparse_local512", lambda L: LogSparse(L, 512)),
                ("strided_match", lambda L: Strided(L, l_str)),
                ("strided_sqrtL", lambda L: Strided(L, l_sqrt)),
                ("fixed_match", lambda L: Fixed(L, l_fix, C_FIXED)),
                ("bf1", lambda L: BF1(L, 64)),
            ]
            for rname, fac in factories:
                t1 = time.time()
                rows = []
                for _w in range(n):
                    rule = fac(L)
                    row, _ = rule_window_metrics(rule, L)
                    if rname.startswith("swa"):
                        st_an = swa_peak_stats(rule.Wp, L)
                        row["swa_closed_form"] = st_an
                    rows.append(row)
                out = aggregate(rows, rname, name, L, n, K, cap_mean)
                if "swa_closed_form" in rows[0]:
                    cf = rows[0]["swa_closed_form"]
                    out["swa_closed_form"] = {k: rnd(v) for k, v in cf.items()}
                res["rows"] = [x for x in res["rows"] if not (x["seq"] == name and x["L"] == L and x["rule"] == rname)]
                res["rows"].append(out)
                print("    %-18s keys_avg=%-10.1f keys_end=%-8d cache_end=%-9d far_mean=%s far_max=%d "
                      "≤3跳=%.4f unreach=%.4f max_hop=%d  %.1fs"
                      % (rname, out["keys_avg"], out["keys_end"], out["cache_end"],
                         rnd(out["far_mean"], 3), out["far_max"], out["far_le3"] or 0,
                         out["far_unreach"] or 0, out["max_hop"], time.time() - t1), flush=True)
            json.dump(res, open(a.out, "w"), ensure_ascii=False, indent=1)
            print("[%s] L=%d 完成 %.0fs → %s" % (name, L, time.time() - t0, a.out), flush=True)
        del ids
    json.dump(res, open(a.out, "w"), ensure_ascii=False, indent=1)
    print("DONE", a.out)


if __name__ == "__main__":
    main()
