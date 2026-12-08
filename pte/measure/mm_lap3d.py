# -*- coding: utf-8 -*-
"""三维 Laplace 变换:在 T 帧时空块内做变换,让变换本身吸收时间冗余(实验文档 9.10)。

在 Laplace 金字塔(laplace_pyramid.py,YCbCr,Y 三层、色度两层)上加一条时间轴:
  原子 = 空间 2D Laplace 原子(各向同性 L2 衰减包络 × 复指数)⊗ 时间 1D 原子 env(t)·exp(2πi f t / T),
  f = 0..T/2;env 为以块中心为心的衰减包络 exp(−|t − c| / τ_t),τ_t = 0 时取平坦包络(即 DFT);τ_t < 0 改用余弦基(DCT-II,镜像边界),相邻两个频率合成一个频带。
  时间轴实化后是 T×T 的可逆矩阵(f=0、f=T/2 各一行实部,其余实部 + 虚部两行),无冗余。
量化:每个 (通道, 层, 时间频带) 一本码本(乘积量化,同空间分通道的约束);
  joint = 一个频带(实 + 虚)一个码字,每位置每块 T/2+1 个码字;split = 实、虚各一个码字,每块 T 个码字。
  f = 0 频带(块内时间均值)码本为原层 × dck(上限 16384),f > 0 频带为原层 × hik。金字塔逐层残差按块进行。
T = 1 即原 2D 金字塔(对照)。一维化:块内每个空间行、每个通道,band = 每个频带一行;pos = 位置主序、频带次序;
  行内 BPE,块末 FRAME。
用法(Mac):PYTHONPATH=PTE python PTE/pte/measure/mm_lap3d.py DATA OUT.json [T,tau,split,hik[,dck] ...]
"""
from __future__ import annotations
import json, os, sys, time
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
from mm_seq import load_frames, psnr, bpe_rows, flatten, radius   # noqa: E402
from mm_temporal import NPER, H   # noqa: E402

LAYERS = [(32, 16, 31), (16, 8, 63), (8, 4, 127)]
KS = [[64, 512, 4096], [64, 512], [64, 512]]
NL = [3, 2, 2]


class Lap3D:
    def __init__(self, T, tau_t, split, hik, dck=1, size=512, nl=NL):
        from pte.data.tokenizers.laplace_pyramid import LapPyramid, rgb_to_ycbcr, ycbcr_to_rgb
        self.P, self.y2r = LapPyramid, ycbcr_to_rgb
        self.planes = lambda fr: rgb_to_ycbcr(torch.from_numpy(np.ascontiguousarray(fr.transpose(0, 3, 1, 2))).float())
        self.size, self.nl = size, nl                                    # 层几何随分辨率:网格边长 n = (size − W) / stride + 1
        self.layers = [(W, st, (size - W) // st + 1) for W, st, _ in LAYERS]
        self.p = LapPyramid(self.layers, size=size, device="cpu")
        self.T, self.D = T, self.p.D
        t = np.arange(T)
        env = np.ones(T) if tau_t <= 0 else np.exp(-np.abs(t - (T - 1) / 2) / tau_t)
        rows, groups = [], []
        if tau_t < 0:                                                    # 余弦基(镜像边界,无周期延拓的块边界跳变);相邻两频成一组
            env = np.ones(T)
            for k in range(T):
                a = np.cos(np.pi * (t + 0.5) * k / T); rows.append(a / np.linalg.norm(a))
            groups = [[0]] + [list(range(k, min(k + 2, T))) for k in range(1, T, 2)]
        for f in range(T // 2 + 1 if tau_t >= 0 else 0):
            a = env * np.exp(2j * np.pi * f * t / T); a = a / np.linalg.norm(a)
            g = [len(rows)]; rows.append(a.real)
            if 0 < f < T / 2:
                g.append(len(rows)); rows.append(a.imag)
            groups.append(g)
        M = np.stack(rows)
        self.cond = float(np.linalg.cond(M))
        self.M, self.Mi = torch.from_numpy(M).float(), torch.from_numpy(np.linalg.inv(M)).float()
        self.bands = [[r] for g in groups for r in g] if split else groups
        self.Kb = [[[min(16384, KS[c][li] * dck) if b == 0 else max(16, int(KS[c][li] * hik)) for b in range(len(self.bands))]
                    for li in range(nl[c])] for c in range(3)]
        x = torch.randn(T, 5, self.D)                                    # 无量化时必须精确可逆
        assert torch.allclose(self.inv(self.fwd(x), 5), x, atol=1e-4)
        self.meta = [(cn, li, self.layers[li][2], self.Kb[c][li]) for c, cn in enumerate(["Y", "Cb", "Cr"]) for li in range(nl[c])]

    def fwd(self, X):                                                    # [T,n,D] → 每频带 [n, d_b]
        Y = torch.einsum("rt,tnd->rnd", self.M, X)
        return [Y[b].permute(1, 0, 2).reshape(X.shape[1], -1) for b in self.bands]

    def inv(self, Bs, n):
        Y = torch.empty(self.T, n, self.D)
        for b, v in zip(self.bands, Bs):
            Y[b] = v.reshape(n, len(b), self.D).permute(1, 0, 2)
        return torch.einsum("tr,rnd->tnd", self.Mi, Y)

    def _quant(self, c, li, res):
        Bs = self.fwd(self.p.analyze(res, li))
        C = self.cent[c][li]
        idx = [self.P._assign(v, k) for v, k in zip(Bs, C)]
        return idx, self.p.synth(self.inv([k[i] for k, i in zip(C, idx)], Bs[0].shape[0]), li)

    def fit(self, blocks, cap=300_000, iters=20):
        g0 = torch.Generator().manual_seed(0)
        self.cent = [[None] * self.nl[c] for c in range(3)]
        for c in range(3):
            for li in range(self.nl[c]):
                feats = [[] for _ in self.bands]
                for pl in blocks:
                    g = pl[c]; rec = torch.zeros_like(g)
                    for lj in range(li):
                        rec = rec + self._quant(c, lj, g - rec)[1]
                    for k, v in enumerate(self.fwd(self.p.analyze(g - rec, li))):
                        feats[k].append(v)
                self.cent[c][li] = []
                for k in range(len(self.bands)):
                    X = torch.cat(feats[k])
                    if len(X) > cap:
                        X = X[torch.randperm(len(X), generator=g0)[:cap]]
                    self.cent[c][li].append(self.P._kmeans(X, self.Kb[c][li][k], iters=iters))

    def encode_block(self, pl):                                          # → list per (c,li) of [nb, n²]
        out = []
        for c in range(3):
            g = pl[c]; rec = torch.zeros_like(g)
            for li in range(self.nl[c]):
                idx, r = self._quant(c, li, g - rec); rec = rec + r
                out.append(torch.stack(idx).numpy())
        return out

    def decode_block(self, toks):
        pl, j = [], 0
        for c in range(3):
            rec = torch.zeros(self.T, self.size, self.size)
            for li in range(self.nl[c]):
                rec = rec + self._synth_codes(c, li, toks[j]); j += 1
            pl.append(rec)
        return self.y2r(pl).clamp(0, 1).permute(0, 2, 3, 1).numpy()

    def _synth_codes(self, c, li, idx):
        C = self.cent[c][li]
        return self.p.synth(self.inv([k[torch.from_numpy(i)] for k, i in zip(C, idx)], idx.shape[1]), li)

    def blocks_of(self, fr):
        return [self.planes(fr[i:i + self.T]) for i in range(0, len(fr), self.T)]


def rows_of(toks_blocks, meta, layout):
    off, base = [], 0
    for m in meta:
        off.append(base + np.cumsum([0] + m[3][:-1])); base += sum(m[3])
    layers = sorted({m[1] for m in meta})
    segs = []
    for toks in toks_blocks:
        for li in layers:
            js = [j for j, m in enumerate(meta) if m[1] == li]
            n = meta[js[0]][2]
            for r in range(n):
                for j in js:
                    x = toks[j][:, r * n:(r + 1) * n].astype(np.int64) + off[j][:, None]      # [nb, n]
                    if layout == "band":
                        segs += [(x[b], "ROW") for b in range(len(x))]
                    else:
                        segs.append((x.T.reshape(-1), "ROW"))
        segs.append((None, "FRAME"))
    return segs, base


def main():
    data, outp = sys.argv[1], sys.argv[2]
    cfgs = sys.argv[3:] or ["1,0,0,1", "8,0,0,1", "8,0,0,0.125", "8,0,1,1", "8,3,0,1", "4,0,0,1", "16,0,0,0.125"]
    merges = [0, 16384, 65536]
    res = json.load(open(outp)) if os.path.exists(outp) else {}
    vids = load_frames(NPER)
    for cfg in cfgs:
        f = cfg.split(","); T, tau, split, hik = int(f[0]), float(f[1]), int(f[2]), float(f[3])
        dck = int(f[4]) if len(f) > 4 else 1
        name = "T%d|tau%g|%s|hik%g" % (T, tau, "split" if split else "joint", hik) + ("|dck%d" % dck if dck > 1 else "")
        if "q|" + name in res and all("%s|%s|M%d" % (name, lay, M) in res for lay in ("band", "pos") for M in merges):
            continue
        t0 = time.time()
        L3 = Lap3D(T, tau, split, hik, dck)
        L3.fit(sum((L3.blocks_of(v[:H]) for v in vids), []))
        tfit = time.time() - t0
        tr = [L3.encode_block(b) for v in vids for b in L3.blocks_of(v[:H])]
        ev, qs = [], []
        for v in vids:
            bl = [L3.encode_block(b) for b in L3.blocks_of(v[H:])]
            ev += bl
            qs.append(psnr(np.concatenate([L3.decode_block(t) for t in bl]), v[H:]))
        q = float(np.mean(qs)); nfr = len(vids) * (NPER - H)
        raw = sum(x.size for t in ev for x in t) / nfr
        res["q|" + name] = dict(psnr=round(q, 3), cond=round(L3.cond, 3), raw_tokens_per_frame=round(raw, 1), fit_sec=round(tfit))
        print("%s: PSNR %.2f  cond %.2f  原始码字/帧 %.0f  fit %.0fs  编码 %.0fs" % (name, q, L3.cond, raw, tfit, time.time() - t0 - tfit), flush=True)
        json.dump(res, open(outp, "w"), ensure_ascii=False, indent=1)
        for lay in ["band", "pos"]:
            (str_, base), (sev, _) = rows_of(tr, L3.meta, lay), rows_of(ev, L3.meta, lay)
            for M in merges:
                key = "%s|%s|M%d" % (name, lay, M)
                if key in res:
                    continue
                t1 = time.time()
                ids, unk = (flatten(sev, base), 0.0) if M == 0 else bpe_rows(str_, sev, base, M)
                tpf = len(ids) / nfr
                res[key] = dict(psnr=round(q, 3), tokens_per_frame=round(tpf, 1), V=int(len(np.unique(ids))), unk=round(unk, 5),
                                R=radius(ids, tpf, [1, 4, 16], 512), sec=round(time.time() - t1, 1))
                json.dump(res, open(outp, "w"), ensure_ascii=False, indent=1)
                r = res[key]
                s = " ".join("%s:%.2f(%d)/Vt%d/k%d" % (u, m["far_mean"], m["far_max"], m["Vt"], m["keys"]) for u, m in r["R"].items())
                print("%-36s tok/帧=%.0f V=%d  %s  %.0fs" % (key, tpf, r["V"], s, r["sec"]), flush=True)


if __name__ == "__main__":
    main()
