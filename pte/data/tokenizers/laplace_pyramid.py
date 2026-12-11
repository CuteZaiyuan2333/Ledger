# -*- coding: utf-8 -*-
"""Laplace 金字塔 tokenizer(2026-07-30 定稿)

从字形生成战役提炼。相对 lap_tokenizer.py 的三处关键修复:
  ① 包络改各向同性 L2:exp(-‖r‖₂/τ)。原可分离形式 exp(-(|x|+|y|)/τ) 的 L1
     范数在 x=c、y=c 两条线上有棱,patch 越大棱越明显,反演后成为贯穿中心的
     十字 artifact。改 L2 后:+4.6dB、cond 7.68→4.25、artifact 消失。
  ② pinv 前去退化行。解析基拉伸到 W×W 后频率变为 fx/W,自共轭原子的数量随 W
     改变,[A.real; A.imag] 会出现零行 → M·Mᵀ 奇异(cond 1e17)→ pinv 输出数值
     垃圾。按行范数过滤后 cond 回到 4-8。
  ③ 码本必须逐层顺序训练:第 li 层的语料要在「前 li 层量化后」的真实残差上采,
     并行采样会让细层看到零残差(前层无损时),码本退化成噪声。

设计约束(来自实测,勿违反):
  · 多通道一律分通道独立码本(乘积量化),禁止拼成联合高维向量。
    实测:3×512 词打平联合 32768 词;3×64 词全面胜联合 512 词。
  · 层级用「几个 token」定义,不是「降采样到多少分辨率」。每层都在原始像素上
    分析,变的只是 patch 大小与数量。
  · 粗层码本要小。K 从 1024 压到 32,重建只掉 0.41dB,而条件熵大幅下降、
    码字形态才真正分化。
"""
from __future__ import annotations
import numpy as np, torch, torch.nn.functional as F

PS = 8                                    # 基函数的参考网格(频率以此为单位)


def _halfplane(ps: int = PS):
    """PS×PS DFT 频率的共轭半平面代表元。"""
    reps, seen = [], set()
    for fx in range(ps):
        for fy in range(ps):
            cj = ((ps - fx) % ps, (ps - fy) % ps)
            if (fx, fy) in seen or cj in seen:
                continue
            seen.add((fx, fy)); reps.append((fx, fy))
    return reps


class LapPyramid:
    """多层 Laplace 金字塔编解码器。

    layers: [(W, stride, n), ...] —— W=patch 边长(原始像素), stride=步长,
            n=网格边长(该层 token 数 = n²)。stride<W 即重叠(粗层建议重叠,
            可消块效应)。
    """

    def __init__(self, layers, size=128, tau=3.0, device=None, dtype=torch.float32):
        if device is None:
            from ... import _accel
            device = _accel.DEV
        self.layers, self.size, self.tau = list(layers), size, tau
        self.dev, self.dtype = device, dtype
        self.reps = _halfplane()
        self.D = 2 * len(self.reps)                       # 实系数维度(68 @ PS=8)
        self.ntok = [n * n for _, _, n in self.layers]
        self.off = np.cumsum([0] + self.ntok)
        self._bas = {}
        for W, st, _ in self.layers:
            if (W, st) not in self._bas:
                self._bas[(W, st)] = self._build(W)
        self.cent = None                                   # [ch][layer] -> [K, D]

    # ---------- 基 ----------
    def _build(self, W):
        y, x = np.mgrid[0:W, 0:W].astype(np.float64)
        xs, ys = x * PS / W, y * PS / W
        c = (W - 1) / 2 * PS / W                           # 连续坐标的真中心
        env = np.exp(-np.sqrt((xs - c) ** 2 + (ys - c) ** 2) / self.tau)   # ① L2 各向同性
        A = np.stack([(env * np.exp(2j * np.pi * (fx * xs + fy * ys) / PS)).reshape(-1)
                      for fx, fy in self.reps])
        A = A / np.linalg.norm(A, axis=1, keepdims=True)
        M = np.concatenate([A.real, A.imag], 0)
        nz = np.linalg.norm(M, axis=1)
        keep = nz > 1e-9 * nz.max()                        # ② 去退化行
        Mi = np.zeros((W * W, M.shape[0]))
        Mi[:, keep] = np.linalg.pinv(M[keep])
        h1 = 0.5 * (1 - np.cos(2 * np.pi * (np.arange(W) + 0.5) / W))      # Hann,COLA
        return (torch.from_numpy(A).to(self.dev),
                torch.from_numpy(Mi).to(self.dev),
                torch.from_numpy((h1[:, None] * h1[None, :]).reshape(-1)).to(self.dev))

    def analyze(self, img, li):
        """img [B,S,S] → 系数 [B, n², D]"""
        W, st, _ = self.layers[li]
        A, _, _ = self._bas[(W, st)]
        U = F.unfold(img[:, None].double(), W, stride=st)
        c = torch.einsum("nk,bkl->bln", A, U.to(torch.complex128))
        return torch.cat([c.real, c.imag], -1).to(self.dtype)

    def synth(self, feat, li):
        """系数 [B, n², D] → 图 [B,S,S](Hann 加权 overlap-add)"""
        W, st, _ = self.layers[li]
        _, Mi, hn = self._bas[(W, st)]
        B, L = feat.shape[0], feat.shape[1]
        rec = torch.einsum("km,blm->blk", Mi, feat.double())
        num = F.fold((rec * hn[None, None]).permute(0, 2, 1), (self.size, self.size), W, stride=st)
        den = F.fold(hn[None, :, None].expand(B, W * W, L), (self.size, self.size), W, stride=st)
        return (num / den.clamp(min=1e-9))[:, 0].to(self.dtype)

    # ---------- 码本 ----------
    @staticmethod
    def _assign(x, C, chunk=65536):
        o = torch.empty(x.shape[0], dtype=torch.long, device=x.device)
        for i in range(0, x.shape[0], chunk):
            o[i:i + chunk] = torch.cdist(x[i:i + chunk], C).argmin(-1)
        return o

    @staticmethod
    def _pp_init(X, K, seed=0, cap=200_000):
        """k-means++ 初始化。超大语料先子采样,否则 K 次全量扫描太贵。"""
        g = torch.Generator(device="cpu").manual_seed(seed)
        Xs = X if X.shape[0] <= cap else X[torch.randperm(X.shape[0], generator=g)[:cap].to(X.device)]
        N = Xs.shape[0]
        cent = torch.empty(K, Xs.shape[1], device=Xs.device, dtype=Xs.dtype)
        cent[0] = Xs[int(torch.randint(0, N, (1,), generator=g).item())]
        d2 = ((Xs - cent[0]) ** 2).sum(-1)
        for k in range(1, K):
            s = d2.clamp(min=0).sum()
            i = (int(torch.multinomial(d2.clamp(min=0) / s, 1).item()) if s > 0
                 else int(torch.randint(0, N, (1,), generator=g).item()))
            cent[k] = Xs[i]
            d2 = torch.minimum(d2, ((Xs - cent[k]) ** 2).sum(-1))
        return cent

    @staticmethod
    def _kmeans(X, K, iters=25, seed=0, init="pp"):
        g = torch.Generator(device="cpu").manual_seed(seed)
        cent = (LapPyramid._pp_init(X, K, seed) if init == "pp"
                else X[torch.randperm(X.shape[0], generator=g)[:K].to(X.device)].clone())
        for _ in range(iters):
            s = torch.zeros_like(cent); cnt = torch.zeros(K, device=X.device)
            for i in range(0, X.shape[0], 65536):
                xb = X[i:i + 65536]
                a = torch.cdist(xb, cent).argmin(-1)
                s.index_add_(0, a, xb); cnt.index_add_(0, a, torch.ones(len(xb), device=X.device))
            dead = cnt == 0
            cent = torch.where(dead[:, None], cent, s / cnt.clamp(min=1)[:, None])
            if dead.any():
                cent[dead] = X[torch.randint(0, X.shape[0], (int(dead.sum()),), generator=g).to(X.device)]
        return cent

    def fit(self, planes_iter, Ks, n_layers=None, sample_rate=0.2, verbose=True,
            iters=25, init="pp", min_full=20000):
        """③ 逐通道逐层顺序训码本。

        planes_iter: 可重复迭代的对象,每次 yield list[Tensor[B,S,S]](按通道)
        Ks:          [[K_layer0, K_layer1, ...] per channel]
        n_layers:    每通道用几层(色度可少于亮度),默认全用
        """
        chunks = list(planes_iter)
        nch = len(chunks[0])
        n_layers = n_layers or [len(self.layers)] * nch
        self.cent = [[None] * len(self.layers) for _ in range(nch)]
        for c in range(nch):
            for li in range(n_layers[c]):
                feats = []
                for pl in chunks:
                    g = pl[c]; rec = torch.zeros_like(g)
                    for lj in range(li):                    # 用已训好的前层量化重建
                        fj = self.analyze(g - rec, lj)
                        q = self.cent[c][lj][self._assign(fj.reshape(-1, self.D), self.cent[c][lj])]
                        rec = rec + self.synth(q.reshape(fj.shape), lj)
                    f = self.analyze(g - rec, li).reshape(-1, self.D)
                    m = torch.rand(f.shape[0], device=f.device) < (1.0 if f.shape[0] < min_full else sample_rate)
                    feats.append(f[m].cpu())
                X = torch.cat(feats).to(self.dev)
                self.cent[c][li] = self._kmeans(X, Ks[c][li], iters=iters, init=init)
                if verbose:
                    print(f"  ch{c} L{li}  K={Ks[c][li]}  语料 {X.shape[0]:,}  "
                          f"({X.shape[0]/Ks[c][li]:.0f} 样本/码字)", flush=True)
        return self

    # ---------- 编解码 ----------
    def encode(self, planes, n_layers=None):
        """planes: list[Tensor[B,S,S]] → list[per-channel LongTensor[B, sum_ntok]]"""
        nch = len(planes); n_layers = n_layers or [len(self.layers)] * nch
        out = []
        for c in range(nch):
            g = planes[c]; rec = torch.zeros_like(g); toks = []
            for li in range(n_layers[c]):
                f = self.analyze(g - rec, li)
                idx = self._assign(f.reshape(-1, self.D), self.cent[c][li]).reshape(f.shape[0], -1)
                rec = rec + self.synth(self.cent[c][li][idx], li)
                toks.append(idx)
            out.append(torch.cat(toks, 1))
        return out

    def decode(self, tokens, n_layers=None):
        """tokens: list[per-channel LongTensor] → list[Tensor[B,S,S]]"""
        nch = len(tokens); n_layers = n_layers or [len(self.layers)] * nch
        out = []
        for c in range(nch):
            B = tokens[c].shape[0]
            img = torch.zeros(B, self.size, self.size, device=self.dev, dtype=self.dtype)
            p = 0
            for li in range(n_layers[c]):
                idx = tokens[c][:, p:p + self.ntok[li]]; p += self.ntok[li]
                img = img + self.synth(self.cent[c][li][idx.clamp(min=0)], li)
            out.append(img)
        return out

    # ---------- 持久化 ----------
    def save(self, path):
        np.savez(path, layers=np.array(self.layers), size=self.size, tau=self.tau,
                 **{f"c{c}_{li}": self.cent[c][li].cpu().numpy()
                    for c in range(len(self.cent)) for li in range(len(self.layers))
                    if self.cent[c][li] is not None})

    @classmethod
    def load(cls, path, device=None):
        z = np.load(path)
        obj = cls([tuple(r) for r in z["layers"]], size=int(z["size"]), tau=float(z["tau"]), device=device)
        nch = 1 + max(int(k.split("_")[0][1:]) for k in z.files if k.startswith("c"))
        obj.cent = [[None] * len(obj.layers) for _ in range(nch)]
        for k in z.files:
            if not k.startswith("c") or "_" not in k: continue
            c, li = k[1:].split("_")
            obj.cent[int(c)][int(li)] = torch.from_numpy(z[k]).to(device)
        return obj


# ---------- 色彩(实测 YCbCr 优于 RGB,色度可少层) ----------
def rgb_to_ycbcr(t):
    R, G, B = t[:, 0], t[:, 1], t[:, 2]
    Y = 0.299 * R + 0.587 * G + 0.114 * B
    return [Y, (B - Y) * 0.564 + 0.5, (R - Y) * 0.713 + 0.5]


def ycbcr_to_rgb(pl):
    Y, Cb, Cr = pl
    return torch.stack([Y + 1.403 * (Cr - 0.5),
                        Y - 0.344 * (Cb - 0.5) - 0.714 * (Cr - 0.5),
                        Y + 1.773 * (Cb - 0.5)], 1)
