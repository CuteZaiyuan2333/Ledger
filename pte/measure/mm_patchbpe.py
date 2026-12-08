# -*- coding: utf-8 -*-
"""一个 patch 一个 id 的可构造性:区域内 BPE(实验文档 9.12)。

以金字塔粗层网格(16×16 像素、31×31)为区域单位,把区域内全部 Laplace 码字(各层、各通道、各时间频带)
按粗到细排成一个「词」,BPE 只在词内合并(不跨区域)——高频的码字组合合成一个 id,罕见组合保留为几个 token。
排序:层 0(Y,Cb,Cr)→ 层 1 → 层 2;层内按通道、频带、区域内网格行优先。网格右 / 下边缘多出的格并入最后一个区域。
序列:区域光栅顺序,每帧(三维时每块)末尾一个 FRAME。量 token / 帧、单 token 区域比例、V_t、键数、跳数。
tokenizer:2D = Lap3D T=1(逐帧金字塔,每区域 31 个码字);3D = 9.10 最优(T=8 余弦,高频 ×1/16,低频 ×4,每区域每块 155 个码字)。
用法(Mac):PYTHONPATH=PTE python PTE/pte/measure/mm_patchbpe.py DATA OUT.json
"""
from __future__ import annotations
import json, os, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from mm_seq import load_frames, radius   # noqa: E402
from mm_temporal import NPER, H   # noqa: E402
from mm_lap3d import Lap3D   # noqa: E402


def region_words(toks_blocks, meta):
    """toks_blocks: list(块) of list((通道,层)) of [nb, n²] → list(块) of list(区域) of int64 码字数组。"""
    n0 = min(m[2] for m in meta)
    off, base = [], 0
    for m in meta:
        off.append(base + np.cumsum([0] + m[3][:-1])); base += sum(m[3])
    order = sorted(range(len(meta)), key=lambda j: (meta[j][1], j))            # 层优先,层内保持通道顺序
    cols = []                                                                  # 每个分量:[n0², 每区域格数] 的码字下标,-1 填充
    for j in order:
        n = meta[j][2]
        f = 2 ** int(round(np.log2(max(1, (n + 1) // (n0 + 1))))) if n > n0 else 1
        r = np.minimum(np.arange(n) // f, n0 - 1)
        reg = (r[:, None] * n0 + r[None, :]).reshape(-1)
        idx = np.argsort(reg, kind="stable"); cnt = np.bincount(reg, minlength=n0 * n0)
        W = cnt.max(); tab = -np.ones((n0 * n0, W), np.int64); start = np.concatenate([[0], np.cumsum(cnt)[:-1]])
        for k in range(W):
            m_ = cnt > k
            tab[m_, k] = idx[start[m_] + k]
        cols.append((j, tab))
    out = []
    for toks in toks_blocks:
        parts = []
        for j, tab in cols:
            x = toks[j].astype(np.int64) + off[j][:, None]                       # [nb, n²]
            for b in range(x.shape[0]):
                v = np.where(tab >= 0, x[b][np.maximum(tab, 0)], -1)
                parts.append(v)
        A = np.concatenate(parts, 1)
        out.append([row[row >= 0] for row in A])
    return out, base


def main():
    data, outp = sys.argv[1], sys.argv[2]
    from tokenizers import Tokenizer, models, trainers
    merges = [0, 16384, 65536, 262144]
    res = json.load(open(outp)) if os.path.exists(outp) else {}
    vids = load_frames(NPER)
    ch = lambda a: "".join(map(chr, (a + 0x10000).tolist()))
    for tk, (T, tau, hik, dck) in {"2D": (1, 0, 1, 1), "3D": (8, -1, 0.0625, 4)}.items():
        t0 = time.time()
        L3 = Lap3D(T, tau, 0, hik, dck)
        L3.fit(sum((L3.blocks_of(v[:H]) for v in vids), []))
        trw, base = region_words([L3.encode_block(b) for v in vids for b in L3.blocks_of(v[:H])], L3.meta)
        evw, _ = region_words([L3.encode_block(b) for v in vids for b in L3.blocks_of(v[H:])], L3.meta)
        nfr = len(vids) * (NPER - H)
        print("%s: 区域 %d / 块,码字 / 区域 %.1f  %.0fs" % (tk, len(evw[0]), np.mean([len(w) for w in evw[0]]), time.time() - t0), flush=True)
        for M in merges:
            key = "%s|M%d" % (tk, M)
            if key in res:
                continue
            t1 = time.time()
            if M == 0:
                seqs = [[w for w in blk] for blk in evw]; V0 = base
            else:
                tok = Tokenizer(models.BPE(unk_token="[UNK]"))
                tr = trainers.BpeTrainer(vocab_size=base + M + 1, special_tokens=["[UNK]"], show_progress=False, min_frequency=2,
                                         initial_alphabet=[chr(0x10000 + i) for i in range(base)], limit_alphabet=base)
                tok.train_from_iterator((ch(w) for blk in trw for w in blk), trainer=tr)
                V0 = tok.get_vocab_size()
                flat = [ch(w) for blk in evw for w in blk]
                enc = tok.encode_batch(flat)
                it = iter(enc); seqs = [[np.array(next(it).ids, np.int64) for _ in blk] for blk in evw]
            lens = np.array([len(w) for blk in seqs for w in blk])
            ids = np.concatenate([np.concatenate(blk + [np.array([V0], np.int64)]) for blk in seqs])
            tpf = len(ids) / nfr
            res[key] = dict(tokens_per_frame=round(tpf, 1), tokens_per_region=round(float(lens.mean()), 2), single=round(float((lens == 1).mean()), 4),
                            le2=round(float((lens <= 2).mean()), 4), vocab=int(V0), V=int(len(np.unique(ids))),
                            R=radius(ids, tpf, [1, 4, 16], 512), sec=round(time.time() - t1, 1))
            json.dump(res, open(outp, "w"), ensure_ascii=False, indent=1)
            r = res[key]
            s = " ".join("%s:%.2f(%d)/Vt%d/k%d" % (u, m["far_mean"], m["far_max"], m["Vt"], m["keys"]) for u, m in r["R"].items())
            print("%-10s tok/帧=%.0f  tok/区域=%.2f 单token=%.1f%% ≤2=%.1f%% V=%d  %s  %.0fs" % (
                key, tpf, r["tokens_per_region"], 100 * r["single"], 100 * r["le2"], r["V"], s, r["sec"]), flush=True)


if __name__ == "__main__":
    main()
