# -*- coding: utf-8 -*-
"""量化时间滞回:改 Laplace tokenizer 的码字分配规则,提高码字的跨帧稳定性(实验文档 9.8 之后)。

逐帧编码;每个 (通道, 层/残差级) 记住上一帧同位置的码字 p,
  若 ||x − C[p]||² ≤ (1+ε)·min_c ||x − C[c]||² 就沿用 p,否则取最近邻(ε=0 即原 tokenizer)。
片段边界清空状态。Laplace 变换和码本都不动,只改分配(有损,失真逐位置不超过最优的 1+ε 倍);
一维化和行内 BPE 沿用 mm_temporal.py(S 逐帧 / PT{T} 时空块)。
用法(Mac):PYTHONPATH=PTE python PTE/pte/measure/mm_hyst.py DATA OUT.json [eps,...]
"""
from __future__ import annotations
import json, os, sys, time
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
from mm_seq import load_frames, _lap, psnr, bpe_rows, flatten, radius   # noqa: E402
from mm_temporal import spatial_rows, block_rows, stability, NPER, H   # noqa: E402


def hyst_assign(x, C, prev, eps, chunk=65536):
    o = torch.empty(x.shape[0], dtype=torch.long)
    for i in range(0, x.shape[0], chunk):
        d = torch.cdist(x[i:i + chunk], C)
        b = d.argmin(-1)
        if prev is not None and eps > 0:
            p = prev[i:i + chunk]
            dp, db = d.gather(1, p[:, None])[:, 0], d.gather(1, b[:, None])[:, 0]
            b = torch.where(dp ** 2 <= (1 + eps) * db ** 2, p, b)
        o[i:i + chunk] = b
    return o


class HQ:
    n = 127
    meta = [("Y", 0, n, 8192), ("Y2", 0, n, 8192), ("Cb", 0, n, 512), ("Cr", 0, n, 512)]

    def __init__(self, train_frames):
        self.it = _lap().LapImageTokenizer(mode="hq")

    def encode_clip(self, fr, eps):
        it, st, out = self.it, {}, []
        for i in range(0, len(fr), 4):
            x = it._feats(fr[i:i + 4])                       # [B,L,3,D]
            for b in range(x.shape[0]):
                tok = np.empty((x.shape[1], 4), np.int32)
                for ch in range(3):
                    d_ = x[b, :, ch]
                    a = hyst_assign(d_, it.cents[ch], st.get(ch), eps); st[ch] = a
                    tok[:, 0 if ch == 0 else ch + 1] = a.numpy()
                    if ch == 0:
                        a2 = hyst_assign(d_ - it.cents[0][a], it.C2, st.get("y2"), eps); st["y2"] = a2
                        tok[:, 1] = a2.numpy()
                out.append(tok)
        return np.stack(out)                                 # [T,L,4]

    def decode(self, tk):
        return np.concatenate([np.asarray(self.it.decode(torch.from_numpy(tk[i:i + 4]).int())) for i in range(0, len(tk), 4)])

    def frames_of(self, tk):
        return [[tk[t, :, j].reshape(self.n, self.n) for j in range(4)] for t in range(len(tk))]


class PYR:
    layers = [(32, 16, 31), (16, 8, 63), (8, 4, 127)]
    Ks = [[64, 512, 4096], [64, 512], [64, 512]]
    nl = [3, 2, 2]

    def __init__(self, train_frames):                        # 与 mm_seq.video_discretize("pyr") 同一套码本训练
        from pte.data.tokenizers.laplace_pyramid import LapPyramid, rgb_to_ycbcr, ycbcr_to_rgb
        self.y2r = ycbcr_to_rgb
        self.planes = lambda fr: rgb_to_ycbcr(torch.from_numpy(np.ascontiguousarray(fr.transpose(0, 3, 1, 2))).float())
        self.pyr = LapPyramid(self.layers, size=512, device="cpu")
        self.pyr.fit([self.planes(train_frames[i:i + 8]) for i in range(0, len(train_frames), 8)],
                     self.Ks, n_layers=self.nl, sample_rate=0.2, verbose=False)
        self.meta = [(cn, li, self.layers[li][2], self.Ks[c][li]) for c, cn in enumerate(["Y", "Cb", "Cr"]) for li in range(self.nl[c])]

    def encode_clip(self, fr, eps):
        pyr, st, out = self.pyr, {}, [[], [], []]
        for i in range(0, len(fr), 4):
            pl = self.planes(fr[i:i + 4])
            for b in range(pl[0].shape[0]):
                for c in range(3):
                    g = pl[c][b:b + 1]; rec = torch.zeros_like(g); toks = []
                    for li in range(self.nl[c]):
                        f = pyr.analyze(g - rec, li).reshape(-1, pyr.D)
                        idx = hyst_assign(f, pyr.cent[c][li], st.get((c, li)), eps); st[(c, li)] = idx
                        rec = rec + pyr.synth(pyr.cent[c][li][idx][None], li)
                        toks.append(idx)
                    out[c].append(torch.cat(toks).numpy())
        return [np.stack(o) for o in out]                     # per channel [T, sum ntok]

    def decode(self, tk):
        rec = []
        for i in range(0, len(tk[0]), 4):
            pl = self.pyr.decode([torch.from_numpy(tk[c][i:i + 4]) for c in range(3)], n_layers=self.nl)
            rec.append(self.y2r(pl).clamp(0, 1).permute(0, 2, 3, 1).numpy())
        return np.concatenate(rec)

    def frames_of(self, tk):
        out = []
        for t in range(len(tk[0])):
            g = []
            for c in range(3):
                p = 0
                for li in range(self.nl[c]):
                    n = self.layers[li][2]; g.append(tk[c][t, p:p + n * n].reshape(n, n)); p += n * n
            out.append(g)
        return out


def main():
    data, outp = sys.argv[1], sys.argv[2]
    epss = [float(e) for e in sys.argv[3].split(",")] if len(sys.argv) > 3 else [0.0, 0.05, 0.15, 0.3, 0.6]
    merges, lays = [0, 16384, 65536], ["S", "PT8", "PT16"]
    res = json.load(open(outp)) if os.path.exists(outp) else {}
    vids = load_frames(NPER)
    trF = np.concatenate([v[:H] for v in vids]); evF = np.concatenate([v[H:] for v in vids])
    for dname, cls in [("pyr", PYR), ("hq", HQ)]:
        D = cls(trF)
        for eps in epss:
            t0 = time.time()
            tr = [D.encode_clip(v[:H], eps) for v in vids]; ev = [D.encode_clip(v[H:], eps) for v in vids]
            Gtr = sum((D.frames_of(t) for t in tr), []); Gev = sum((D.frames_of(t) for t in ev), [])
            q = float(np.mean([psnr(D.decode(t), v[H:]) for t, v in zip(ev, vids)]))
            st = stability(Gev, D.meta)
            res["stab|%s|e%g" % (dname, eps)] = dict(psnr=round(q, 3), stability=st)
            print("%s ε=%g: PSNR %.2f  稳定性 %s  %.0fs" % (dname, eps, q, st, time.time() - t0), flush=True)
            for lay in lays:
                if lay == "S":
                    (str_, base), (sev, _) = spatial_rows(Gtr, D.meta), spatial_rows(Gev, D.meta)
                else:
                    T = int(lay[2:])
                    (str_, base), (sev, _) = block_rows(Gtr, D.meta, T, False), block_rows(Gev, D.meta, T, False)
                for M in merges:
                    key = "%s|e%g|%s|M%d" % (dname, eps, lay, M)
                    if key in res:
                        continue
                    t0 = time.time()
                    ids, unk = (flatten(sev, base), 0.0) if M == 0 else bpe_rows(str_, sev, base, M)
                    tpf = len(ids) / len(Gev)
                    res[key] = dict(psnr=round(q, 3), tokens_per_frame=round(tpf, 1), V=int(len(np.unique(ids))), unk=round(unk, 5),
                                    R=radius(ids, tpf, [1, 4, 16], 512), sec=round(time.time() - t0, 1))
                    json.dump(res, open(outp, "w"), ensure_ascii=False, indent=1)
                    r = res[key]
                    s = " ".join("%s:%.2f(%d)/Vt%d/k%d" % (u, m["far_mean"], m["far_max"], m["Vt"], m["keys"]) for u, m in r["R"].items())
                    print("%-20s tok/帧=%.0f V=%d  %s  %.0fs" % (key, tpf, r["V"], s, r["sec"]), flush=True)


if __name__ == "__main__":
    main()
