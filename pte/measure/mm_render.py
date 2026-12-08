# -*- coding: utf-8 -*-
"""把 mm_seq.py 用到的几种离散化渲染成可看可听的样例(重建一律用各 tokenizer 自己的 decode;BPE 无损,不影响质量)。
视频:每段原片第 30–89 帧(2 秒;前 30 帧是金字塔码本的训练帧),2×2 拼图 原始 | hq / rgb | 金字塔,标注 PSNR。
音频:LibriSpeech 留出说话人两句 + lap_demo 配乐一段,依次为 原始 → 各离散化,中间留 0.7 秒静音。
"""
from __future__ import annotations
import os, subprocess, sys
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
from mm_seq import load_frames, _lap, audio_utts, audio_tokenizer, lsd, REPO   # noqa: E402

OUT = Path(sys.argv[2]); OUT.mkdir(parents=True, exist_ok=True)
DATA = sys.argv[1]
FF = "/opt/homebrew/bin/ffmpeg"


def psnr1(a, b):
    return 10 * np.log10(1.0 / max(float(((a - b) ** 2).mean()), 1e-12))


def video():
    import cv2
    from pte.data.tokenizers.laplace_pyramid import LapPyramid, rgb_to_ycbcr, ycbcr_to_rgb
    vids = load_frames(90)
    names = ["abomb", "expedition50", "wonderful"]
    lm = _lap()
    tok = {m: lm.LapImageTokenizer(mode=m) for m in ("hq", "rgb")}
    layers = [(32, 16, 31), (16, 8, 63), (8, 4, 127)]
    Ks = [[64, 512, 4096], [64, 512], [64, 512]]; nl = [3, 2, 2]
    planes = lambda fr: rgb_to_ycbcr(torch.from_numpy(np.ascontiguousarray(fr.transpose(0, 3, 1, 2))).float())
    pyr = LapPyramid(layers, size=512, device="cpu")
    tr = np.concatenate([v[:30] for v in vids])
    pyr.fit([planes(tr[i:i + 8]) for i in range(0, len(tr), 8)], Ks, n_layers=nl, sample_rate=0.2, verbose=False)
    for v, nm in zip(vids, names):
        fr = v[30:90]
        rec = {}
        for m, it in tok.items():
            rec[m] = np.concatenate([np.asarray(it.decode(it.encode(fr[i:i + 4]))) for i in range(0, len(fr), 4)])
        pr = []
        for i in range(0, len(fr), 4):
            pl = pyr.decode(pyr.encode(planes(fr[i:i + 4]), n_layers=nl), n_layers=nl)
            pr.append(ycbcr_to_rgb(pl).clamp(0, 1).permute(0, 2, 3, 1).numpy())
        rec["pyr"] = np.concatenate(pr)
        ps = {m: np.mean([psnr1(rec[m][t], fr[t]) for t in range(len(fr))]) for m in rec}
        tmp = OUT / ("_%s" % nm); tmp.mkdir(exist_ok=True)
        lab = [("原始 original", None), ("hq  %.1f dB" % ps["hq"], "hq"), ("rgb  %.1f dB" % ps["rgb"], "rgb"), ("pyramid  %.1f dB" % ps["pyr"], "pyr")]
        for t in range(len(fr)):
            tiles = []
            for text, m in lab:
                im = (np.clip(fr[t] if m is None else rec[m][t], 0, 1) * 255).astype(np.uint8).copy()
                cv2.putText(im, text.split("  ")[0] if m is None else text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 0), 2)
                tiles.append(im)
            g = np.concatenate([np.concatenate(tiles[:2], 1), np.concatenate(tiles[2:], 1)], 0)
            cv2.imwrite(str(tmp / ("%03d.png" % t)), g[:, :, ::-1])
        out = OUT / ("video_%s_2x2.mp4" % nm)
        subprocess.run([FF, "-y", "-loglevel", "error", "-framerate", "30", "-i", str(tmp / "%03d.png"),
                        "-c:v", "libx264", "-crf", "12", "-pix_fmt", "yuv420p", str(out)], check=True)
        for f in tmp.iterdir(): f.unlink()
        tmp.rmdir()
        print("video", nm, {m: round(x, 2) for m, x in ps.items()}, out.stat().st_size // 1024, "KB", flush=True)


def audio():
    import soundfile as sf
    trU, evU = audio_utts(DATA, 10, 30)
    clips = []
    picks = [i for i, w in enumerate(evU) if 6 * 16000 < len(w) < 12 * 16000]
    clips.append(("speech1", evU[picks[0]])); clips.append(("speech2", evU[picks[len(picks) // 2]]))
    m, sr = sf.read(str(REPO / "lap_demo" / "film_music_wonderful_orig.wav"))
    clips.append(("music", (m.mean(1) if m.ndim > 1 else m).astype(np.float64)))
    names = ["b20u", "b34k64", "b20k64", "b10k1024"]
    ats = {n: audio_tokenizer(n, trU) for n in names}
    gap = np.zeros(int(0.7 * 16000))
    for cn, w in clips:
        segs, info = [w / max(1e-9, np.abs(w).max()) * 0.9], []
        for n in names:
            at = ats[n]
            sh, gn = at.encode(w)
            r = at.decode(sh, gn).double().numpy()[: len(w)]
            ww = w[: len(r)]
            snr = 10 * np.log10((ww ** 2).sum() / max(((ww - r) ** 2).sum(), 1e-12))
            info.append("%s SNR %.1f LSD %.2f" % (n, snr, lsd(ww, r)))
            segs.append(r / max(1e-9, np.abs(w).max()) * 0.9)
        y = np.concatenate([np.concatenate([s, gap]) for s in segs]).astype(np.float32)
        out = OUT / ("audio_%s_orig_b20u_b34k64_b20k64_b10k1024.wav" % cn)
        sf.write(str(out), y, 16000)
        print("audio", cn, "%.1fs" % (len(w) / 16000), "; ".join(info), flush=True)


if __name__ == "__main__":
    audio(); video()
