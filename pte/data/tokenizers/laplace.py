# -*- coding: utf-8 -*-
"""多模态 Laplace tokenizer 定版包(2026-07-27)。

统一原理:局部 Laplace 变换(自带衰减的振荡原子)忠实记录物理信号,
符号冻结、语义在嵌入;分通道并行量化(图像=RGB,音频=频带);
数学可逆,量化为唯一损失源。

  图像: LapImageTokenizer  默认 hq 模式:YCbCr + Y 残差二级 RVQ
        词表 lap_vocab_ycc_8192.npz(Y8192/Cb512/Cr512)+ lap_vocab_ycc_rvq2.npy(Y残差8192)
        六域语料,8×8 patch,stride 4,512² → 16384 位置 × 4 token(y,y2,cb,cr)
        mode="rgb" 回退 3 通道 K1024(lap_vocab_universal3_pc_1024.npy)
  音频: LapAudioTokenizer  词表 lap_audio_vocab_b20_universal.npz
        混合语料(LibriSpeech 900 + 电影音轨 56),20 频带增益-形状 VQ
        窗 128@16kHz,stride 64 → 250 帧/s × 20×(形状+增益) token

黄金测试:python -m pte.data.tokenizers.laplace
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

MM = Path.home() / "mm_test"
try:                                                       # 与其余模块共用设备选择(PTE_DEVICE 可覆盖)
    from ... import _accel
    DEV = _accel.DEV
except ImportError:                                        # 脱离包单独运行(如复制到别处)时退回旧行为
    DEV = "cuda" if torch.cuda.is_available() else "cpu"


# ══════════════════════════ 音频 ══════════════════════════
class LapAudioTokenizer:
    """1D 阻尼振荡基(gammatone 同族),纯纹理感知、零语音先验。"""
    W, ST, SR = 128, 64, 16000

    def __init__(self, vocab=MM / "lap_audio_vocab_b20_universal.npz"):
        W = self.W
        t = np.arange(W).astype(np.float64)
        c0 = (W - 1) / 2
        env = np.exp(-np.abs(t - c0) / 32.0)
        atoms = []
        for f in range(0, W // 2 + 1):                    # 半平面 65 代表元
            a = env * np.exp(2j * np.pi * f * t / W)
            atoms.append(a / np.linalg.norm(a))
        A = np.stack(atoms)
        M = np.concatenate([A.real, A.imag], 0)
        assert np.linalg.matrix_rank(M) == W
        self.At = torch.from_numpy(A).to(DEV)
        self.Mi = torch.from_numpy(np.linalg.pinv(M)).to(DEV)
        z = np.load(vocab)
        self.edges = z["edges"].tolist()
        self.cents = [torch.from_numpy(z[f"band{i}"]).to(DEV)
                      for i in range(len(self.edges) - 1)]
        self.bd = [torch.tensor(list(range(a0, a1)) + [65 + n for n in range(a0, a1)],
                                device=DEV)
                   for a0, a1 in zip(self.edges[:-1], self.edges[1:])]
        self.glev = torch.logspace(-4, 0.5, 64).to(DEV)   # 6bit 对数增益
        self.vocab_sizes = [c.shape[0] for c in self.cents]

    def _coeffs(self, wav):
        x = torch.as_tensor(wav, device=DEV, dtype=torch.float64)
        fr = x.unfold(0, self.W, self.ST)
        cc = torch.einsum("nk,lk->ln", self.At, fr.to(torch.complex128))
        return torch.cat([cc.real, cc.imag], -1).float()

    def encode(self, wav):
        """wav [T] float → (shape_ids [L,B] int32, gain_ids [L,B] int8)"""
        f = self._coeffs(wav)
        sh = torch.empty(f.shape[0], len(self.bd), dtype=torch.int32, device=DEV)
        gn = torch.empty_like(sh, dtype=torch.uint8)
        for i, bd in enumerate(self.bd):
            xb = f[:, bd]
            g = xb.norm(dim=-1, keepdim=True).clamp(min=1e-6)
            sh[:, i] = torch.cdist(xb / g, self.cents[i]).argmin(-1).int()
            gn[:, i] = (torch.log(g) - torch.log(self.glev)[None]).abs().argmin(-1).to(torch.uint8)
        return sh, gn

    def decode(self, sh, gn):
        """token → wav [T] float32(Hann-COLA)"""
        L = sh.shape[0]
        feat = torch.zeros(L, 130, device=DEV)
        for i, bd in enumerate(self.bd):
            feat[:, bd] = self.cents[i][sh[:, i].long()] * self.glev[gn[:, i].long()][:, None]
        rec = torch.einsum("km,lm->lk", self.Mi, feat.double())
        W, ST = self.W, self.ST
        h = torch.from_numpy(0.5 * (1 - np.cos(2 * np.pi * (np.arange(W) + 0.5) / W))).to(DEV)
        T_ = (L - 1) * ST + W
        num = torch.zeros(T_, device=DEV, dtype=torch.float64)
        den = torch.zeros(T_, device=DEV, dtype=torch.float64)
        idx = (torch.arange(L, device=DEV)[:, None] * ST
               + torch.arange(W, device=DEV)[None, :]).reshape(-1)
        num.scatter_add_(0, idx, (rec * h[None, :]).reshape(-1))
        den.scatter_add_(0, idx, h.repeat(L))
        return (num / den.clamp(min=1e-9)).float()

    @property
    def kbps(self):
        bits = sum(np.log2(k) + 6 for k in self.vocab_sizes)
        return self.SR / self.ST * bits / 1000


# ══════════════════════════ 图像 ══════════════════════════
class LapImageTokenizer:
    """2D Laplace patch 基,hq=YCbCr(Y 重词表+残差二级)/ rgb=RGB 分通道。"""
    _R2Y = np.array([[0.299, 0.587, 0.114], [-0.168736, -0.331264, 0.5],
                     [0.5, -0.418688, -0.081312]], dtype=np.float64)
    _Y2R = np.linalg.inv(_R2Y)

    def __init__(self, vocab=None, stride=4, mode="hq"):
        import sys
        sys.path.insert(0, str(MM))
        from lap_tokenizer import LapTokenizer, PS
        self.tk = LapTokenizer("exact")
        self.PS, self.stride, self.mode = PS, stride, mode
        if mode == "hq":
            z = np.load(vocab or MM / "lap_vocab_ycc_8192.npz")
            self.cents = [torch.from_numpy(z[k]).to(DEV) for k in ("y", "cb", "cr")]
            self.C2 = torch.from_numpy(np.load(MM / "lap_vocab_ycc_rvq2.npy")).to(DEV)
        else:
            cb = np.load(vocab or MM / "lap_vocab_universal3_pc_1024.npy")
            self.cents = [torch.from_numpy(cb[ch]).to(DEV) for ch in range(3)]
            self.C2 = None
        self.K = self.cents[0].shape[0]
        h1 = 0.5 * (1 - np.cos(2 * np.pi * (np.arange(PS) + 0.5) / PS))
        self.w = torch.from_numpy((h1[:, None] * h1[None, :]).reshape(-1)).to(DEV)

    @staticmethod
    def _assign(d_, C):
        a = torch.empty(d_.shape[0], dtype=torch.long, device=DEV)
        for i0 in range(0, d_.shape[0], 65536):
            a[i0:i0+65536] = torch.cdist(d_[i0:i0+65536], C).argmin(-1)
        return a

    def _feats(self, frames):
        x = np.asarray(frames, dtype=np.float64)
        if self.mode == "hq":
            x = x @ self._R2Y.T
            x[..., 1:] += 0.5
        c = self.tk.coeffs_strided(x.astype(np.float32), self.stride)
        return torch.cat([c.real, c.imag], -1).float()

    def encode(self, frames):
        """[T,512,512,3] 0..1 → tokens [T,L,4](hq: y,y2,cb,cr)/ [T,L,3](rgb)"""
        x = self._feats(frames)
        T_, L = x.shape[:2]
        nt = 4 if self.C2 is not None else 3
        out = torch.empty(T_, L, nt, dtype=torch.int32, device=DEV)
        for ch in range(3):
            d_ = x[:, :, ch].reshape(-1, x.shape[-1])
            a = self._assign(d_, self.cents[ch])
            col = ch if self.C2 is None else (0 if ch == 0 else ch + 1)
            out[:, :, col] = a.int().reshape(T_, L)
            if ch == 0 and self.C2 is not None:
                r = d_ - self.cents[0][a]
                out[:, :, 1] = self._assign(r, self.C2).int().reshape(T_, L)
        return out

    def decode(self, tokens, size=512):
        T_, L, nt = tokens.shape
        D = self.cents[0].shape[1]
        ri = torch.empty(T_, L, 3, D, dtype=torch.float64, device=DEV)
        for ch in range(3):
            col = ch if nt == 3 else (0 if ch == 0 else ch + 1)
            q = self.cents[ch][tokens[:, :, col].long().reshape(-1)]
            if ch == 0 and nt == 4:
                q = q + self.C2[tokens[:, :, 1].long().reshape(-1)]
            ri[:, :, ch] = q.double().reshape(T_, L, D)
        rec = torch.einsum("km,tlcm->tlck", self.tk.Minv, ri)
        num = (rec * self.w[None, None, None, :]).reshape(T_, L, 3 * self.PS ** 2).permute(0, 2, 1)
        num = F.fold(num, (size, size), self.PS, stride=self.stride)
        den = F.fold(self.w.repeat(3)[None, :, None].expand(T_, 3 * self.PS ** 2, L),
                     (size, size), self.PS, stride=self.stride)
        out = (num / den.clamp(min=1e-9)).permute(0, 2, 3, 1)
        if self.mode == "hq":
            y = out.cpu().numpy().astype(np.float64)
            y[..., 1:] -= 0.5
            return torch.from_numpy(np.clip(y @ self._Y2R.T, 0, 1))
        return out.clamp(0, 1)


# ══════════════════════════ 黄金测试 ══════════════════════════
if __name__ == "__main__":
    import glob, soundfile as sf
    print("── 音频 ──")
    at = LapAudioTokenizer()
    print(f"频带 {len(at.vocab_sizes)},词汇 {at.vocab_sizes}(计 {sum(at.vocab_sizes):,}),"
          f"{at.kbps:.0f} kbps")
    for name in ("speech_libri", "film_music_wonderful"):
        w0, _ = sf.read(MM / f"audio_demo/{name}_orig.wav", dtype="float32")
        rec = at.decode(*at.encode(w0))
        ref = torch.as_tensor(w0, device=rec.device)[:len(rec)]
        s = 10 * np.log10(float((ref ** 2).mean()) / float(((rec - ref) ** 2).mean()))
        print(f"  {name:24s} SNR {s:6.2f} dB")

    print("── 图像 ──")
    it = LapImageTokenizer()
    print(f"hq 模式:Y{it.K}+RVQ2·8192+Cb/Cr512 = {it.K * 2 + 1024:,} 词,4 token/位置")
    from lap_vis2 import frames_of, psnr
    v = [x for x in sorted(glob.glob(str(MM / "data/video/*.mp4"))) if "Expedition50" in x][0]
    ims = frames_of(v, 957)[951:954]
    rec = it.decode(it.encode(ims)).cpu().numpy()
    print(f"  film 3 帧 PSNR {np.mean([psnr(rec[i], ims[i]) for i in range(3)]):.2f} dB")
    print("GOLDEN OK")
