# -*- coding: utf-8 -*-
"""视频时间轴 BPE:把「处理帧」从单帧矩阵换成 T 帧的时空块(实验文档 9.10)。

在 mm_seq.py 的离散化(hq / 金字塔)之上,只改一维化方式,BPE 仍然只在行内:
  S       基线:逐帧、逐行(每行一个通道),即 9.7 的最优摆放
  PT{T}   时空块:每 T 帧一块;块内每个空间行、每个通道一行,行内按「位置主序、时间次序」排开
          (位置 p 的 T 个码字相邻),BPE 因而能沿时间合并;块末 FRAME
  DPT{T}  同 PT,但与上一帧同位置同码的码字替换成一个共用的 SAME 符号(无损的符号层变换)
另报各通道「与上一帧同位置同码」的比例(码字的时间稳定性),它决定了时间合并的上限。
"""
from __future__ import annotations
import json, os, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from mm_seq import load_frames, video_discretize, bpe_rows, flatten, radius   # noqa: E402

NPER, H = 128, 64          # 每段取 128 帧:前 64 训练,后 64 评测(T 整除 64,块不跨片段)


def grids(frames_of, tk):
    return frames_of(tk)   # list(帧) of list(每个 (通道,层) 网格 [n,n])


def spatial_rows(G, meta):
    off = np.cumsum([0] + [m[3] for m in meta]); layers = sorted({m[1] for m in meta})
    segs = []
    for g in G:
        for li in layers:
            js = [j for j, m in enumerate(meta) if m[1] == li]
            for r in range(meta[js[0]][2]):
                for j in js:
                    segs.append((g[j][r].astype(np.int64) + off[j], "ROW"))
        segs.append((None, "FRAME"))
    return segs, int(off[-1])


def block_rows(G, meta, T, delta):
    off = np.cumsum([0] + [m[3] for m in meta]); base = int(off[-1])
    SAME = base                                          # 共用的「同上一帧」符号
    layers = sorted({m[1] for m in meta})
    segs = []
    for b in range(0, len(G), T):
        blk = G[b:b + T]
        for li in layers:
            js = [j for j, m in enumerate(meta) if m[1] == li]
            for r in range(meta[js[0]][2]):
                for j in js:
                    x = np.stack([g[j][r] for g in blk]).astype(np.int64) + off[j]     # [T, n]
                    if delta:
                        same = np.zeros_like(x, dtype=bool); same[1:] = x[1:] == x[:-1]
                        x = np.where(same, SAME, x)
                    segs.append((x.T.reshape(-1), "ROW"))                        # 位置主序、时间次序
        segs.append((None, "FRAME"))
    return segs, base + (1 if delta else 0)


def stability(G, meta):
    out = {}
    for j, m in enumerate(meta):
        eq = [float((G[t][j] == G[t - 1][j]).mean()) for t in range(1, len(G)) if t % H != 0]
        out["%s%d" % (m[0], m[1])] = round(float(np.mean(eq)), 4)
    return out


def main():
    data, outp = sys.argv[1], sys.argv[2]
    merges = [0, 16384, 65536]
    res = json.load(open(outp)) if os.path.exists(outp) else {}
    vids = load_frames(NPER)
    trF = np.concatenate([v[:H] for v in vids]); evF = np.concatenate([v[H:] for v in vids])
    for dname in ["hq", "pyr"]:
        t0 = time.time()
        frames_of, enc, tk_ev, q, meta = video_discretize(dname, trF, evF)
        Gtr, Gev = grids(frames_of, enc(trF)), grids(frames_of, tk_ev)
        st = stability(Gev, meta)
        print("video %s: PSNR %.2f  时间稳定性 %s  %.0fs" % (dname, q, st, time.time() - t0), flush=True)
        res["stability|%s" % dname] = st
        for lay in ["S", "PT4", "PT8", "PT16", "DPT8"]:
            if lay == "S":
                (str_, base), (sev, _) = spatial_rows(Gtr, meta), spatial_rows(Gev, meta)
            else:
                T = int(lay.lstrip("DPT")); d = lay.startswith("D")
                (str_, base), (sev, _) = block_rows(Gtr, meta, T, d), block_rows(Gev, meta, T, d)
            for M in merges:
                key = "%s|%s|M%d" % (dname, lay, M)
                if key in res:
                    continue
                t0 = time.time()
                ids, unk = (flatten(sev, base), 0.0) if M == 0 else bpe_rows(str_, sev, base, M)
                tpf = len(ids) / len(evF)
                res[key] = dict(psnr=round(q, 3), tokens_per_frame=round(tpf, 1), V=int(len(np.unique(ids))), unk=round(unk, 5),
                                R=radius(ids, tpf, [1, 4, 16], 512), sec=round(time.time() - t0, 1))
                json.dump(res, open(outp, "w"), ensure_ascii=False, indent=1)
                r = res[key]
                s = " ".join("%s:%.2f(%d)/Vt%d/k%d" % (u, m["far_mean"], m["far_max"], m["Vt"], m["keys"]) for u, m in r["R"].items())
                print("%-16s tok/帧=%.0f V=%d  %s  %.0fs" % (key, tpf, r["V"], s, r["sec"]), flush=True)


if __name__ == "__main__":
    main()
