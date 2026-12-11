# -*- coding: utf-8 -*-
"""视频 → YCbCr 三通道独立码本 token(用户设计 2026-08-01)。

★Y(灰度)当版本键,决定"存在性";Cb/Cr 旁挂做内容 payload。
★三通道各自独立码本(乘积量化),绝不拼联合向量 —— 联合码本 K/L≈1 会退化(CIFAR 定论),
  且实测同 K 下联合与 Y 的稳定性差异只来自格子粗细,不是通道本身。
★Y 码本取 K64:前置判据实测静止桶翻码 8.6%(Emu3 同库 97%)、运动桶 98.9%,
  是四个候选里唯一把类型轴从噪声变成信号的档位。

产物 ~/mm_test/vycc/{name}.npy  [T, P, 3] uint8  (Y/Cb/Cr 码)
     ~/mm_test/vycc/cent.npz    三通道码本 + meta
"""
import os, sys, glob, json, time
import numpy as np, torch
from pathlib import Path

MM = Path.home() / "mm_test"
try:                                                       # 与其余模块共用设备选择(PTE_DEVICE 可覆盖)
    from pte import _accel
    DEV = _accel.DEV
except ImportError:                                        # 未安装本仓库时退回旧行为
    DEV = "cuda"

_src = open(Path(__file__).with_name("vid_lap_tok.py")).read().split("vids = sorted(")[0]
exec(_src)                                    # 定版基 + frames_of/encode/decode/psnr

S = int(os.environ.get("V_S", "16"))          # ★16×16 patch 网格(帧 128×128),P=256
KY = int(os.environ.get("V_KY", "64"))
KC = int(os.environ.get("V_KC", "32"))
MAXF = int(os.environ.get("V_MAXF", "250"))
OUT = MM / "vycc"; OUT.mkdir(exist_ok=True)
P = S * S

def to_ycbcr(f):
    r, g, b = f[..., 0], f[..., 1], f[..., 2]
    y = 0.299 * r + 0.587 * g + 0.114 * b
    return np.stack([y, (b - y) * 0.564, (r - y) * 0.713], -1)

vids = sorted(glob.glob(str(MM / "data/video/*.mp4")))
tr_v, va_v = vids[:-8], vids[-8:]
print(f"视频 {len(vids)}  网格 {S}×{S}(P={P})  帧 {S*PS}×{S*PS}  {FPS}fps  "
      f"码本 Y{KY}/Cb{KC}/Cr{KC}", flush=True)

# ── 拟合三通道码本 ──
from sklearn.cluster import MiniBatchKMeans
rng = np.random.default_rng(0)
buf = [[], [], []]
for v in tr_v[::3][:16]:
    f = frames_of(v, 80)
    if f is None: continue
    c = encode(to_ycbcr(f))                                   # [T,P,3,N] 复
    for ch in range(3):
        x = torch.view_as_real(c[:, :, ch]).reshape(-1, 2 * N).float()
        sel = rng.choice(x.shape[0], min(30000, x.shape[0]), replace=False)
        buf[ch].append(x[sel].cpu().numpy())
cents = []
for ch, K in enumerate((KY, KC, KC)):
    X = np.concatenate(buf[ch])
    km = MiniBatchKMeans(K, batch_size=8192, n_init=3, random_state=0).fit(X)
    cents.append(torch.from_numpy(km.cluster_centers_).float().to(DEV))
    print(f"  通道{ch} K={K} 拟合完成 (样本 {X.shape[0]:,})", flush=True)
np.savez(OUT / "cent.npz", Y=cents[0].cpu().numpy(), Cb=cents[1].cpu().numpy(),
         Cr=cents[2].cpu().numpy(), S=S, PS=PS, KY=KY, KC=KC, FPS=FPS)

@torch.no_grad()
def tok(frames):
    c = encode(to_ycbcr(frames))
    out = torch.empty(c.shape[0], c.shape[1], 3, dtype=torch.uint8, device=DEV)
    for ch in range(3):
        x = torch.view_as_real(c[:, :, ch]).reshape(c.shape[0] * c.shape[1], -1).float()
        out[:, :, ch] = torch.cdist(x, cents[ch]).argmin(-1).reshape(
            c.shape[0], c.shape[1]).to(torch.uint8)
    return out

t0 = time.time(); meta = []
for i, v in enumerate(vids):
    name = Path(v).stem
    op = OUT / f"{name}.npy"
    if op.exists():
        meta.append({"name": name, "T": int(np.load(op, mmap_mode="r").shape[0]),
                     "val": v in va_v}); continue
    f = frames_of(v, MAXF)
    if f is None or len(f) < 24: continue
    np.save(op, tok(f).cpu().numpy())
    meta.append({"name": name, "T": len(f), "val": v in va_v})
    if (i + 1) % 10 == 0:
        print(f"  {i+1}/{len(vids)}  {time.time()-t0:.0f}s", flush=True)
json.dump(meta, open(OUT / "meta.json", "w"))
TT = sum(m["T"] for m in meta)
print(f"\n完成 {len(meta)} 段 / {TT:,} 帧 ({TT/FPS/60:.1f} 分钟) / {TT*P*3/1e6:.1f} M token", flush=True)

# ── 复核前置判据(在新网格与三通道下) ──
f = frames_of(va_v[0], 60); t = tok(f)
ft = torch.from_numpy(f).to(DEV)
pp = ft.reshape(len(f), S, PS, S, PS, 3).permute(0, 1, 3, 2, 4, 5).reshape(len(f), P, -1)
dp = (pp[1:] - pp[:-1]).abs().mean(-1)
fl = (t[1:, :, 0] != t[:-1, :, 0]).float()
st = dp < 0.005
print(f"复核 Y 翻码率:总 {100*fl.mean():.1f}%  静止桶 {100*fl[st].mean():.1f}%  "
      f"运动桶 {100*fl[dp>0.15].mean():.1f}%", flush=True)
vt = [len(torch.unique(t[:T, ::4, 0])) for T in (4, 8, 16, 32, 60)]
vtp = [float(np.mean([len(torch.unique(t[:T, p, 0])) for p in range(0, P, 4)]))
       for T in (4, 8, 16, 32, 60)]
print(f"每位置时间轴 V_t (T=4/8/16/32/60): " + " / ".join(f"{v:.2f}" for v in vtp) +
      f"   T=16 时压缩 {16/vtp[2]:.2f}×", flush=True)
print("VYCC ENC DONE", flush=True)
