# -*- coding: utf-8 -*-
"""渲染 9.11 的几种离散化几何(三维 Laplace,T=8 余弦,高频码本 ×1/16),看主观质量。
每段原片评测帧 64–127(码本只在 0–63 帧上训练),2×2 拼图:原始 | 512 Y3/C2 / 512 Y3/C1 | 256 Y3/C2(双三次上采样回 512),
标注 PSNR@512;另存每段第 32 帧中心 256×256 的放大裁切(2× 最近邻)。
用法(Mac):PYTHONPATH=PTE python PTE/pte/measure/mm_render3d.py OUTDIR
"""
from __future__ import annotations
import subprocess, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from mm_seq import load_frames   # noqa: E402
from mm_temporal import NPER, H   # noqa: E402
from mm_lap3d import Lap3D   # noqa: E402
from mm_geom import resize   # noqa: E402

OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True)
FF = "/opt/homebrew/bin/ffmpeg"
CFGS = [("512 Y3/C2 (7.6k tok/f)", 512, [3, 2, 2], 4), ("512 Y3/C1 (5.3k tok/f)", 512, [3, 1, 1], 4), ("256 Y3/C2 (1.7k tok/f)", 256, [3, 2, 2], 1)]


def psnr1(a, b):
    return 10 * np.log10(1.0 / max(float(((a - b) ** 2).mean()), 1e-12))


def main():
    import cv2
    vids0 = load_frames(NPER)
    names = ["abomb", "expedition50", "wonderful"]
    recs = []
    for lab, size, nl, dck in CFGS:
        vids = [resize(v, size) for v in vids0]
        L3 = Lap3D(8, -1, 0, 0.0625, dck, size=size, nl=nl)
        L3.fit(sum((L3.blocks_of(v[:H]) for v in vids), []))
        recs.append([np.clip(resize(np.concatenate([L3.decode_block(L3.encode_block(b)) for b in L3.blocks_of(v[H:])]), 512), 0, 1)
                     for v in vids])
        print(lab, "done", flush=True)
    for k, nm in enumerate(names):
        fr = vids0[k][H:]
        ps = [np.mean([psnr1(r[k][t], fr[t]) for t in range(len(fr))]) for r in recs]
        labs = ["original"] + ["%s %.1f dB" % (c[0], p) for c, p in zip(CFGS, ps)]
        tmp = OUT / ("_%s" % nm); tmp.mkdir(exist_ok=True)
        for t in range(len(fr)):
            tiles = []
            for i, im in enumerate([fr[t]] + [r[k][t] for r in recs]):
                im = (im * 255).astype(np.uint8).copy()
                cv2.putText(im, labs[i], (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 0), 2)
                tiles.append(im)
            g = np.concatenate([np.concatenate(tiles[:2], 1), np.concatenate(tiles[2:], 1)], 0)
            cv2.imwrite(str(tmp / ("%03d.png" % t)), g[:, :, ::-1])
            if t == 32:
                crop = [np.repeat(np.repeat((x[128:384, 128:384] * 255).astype(np.uint8), 2, 0), 2, 1) for x in [fr[t]] + [r[k][t] for r in recs]]
                crop = [cv2.putText(c.copy(), labs[i], (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 0), 2) for i, c in enumerate(crop)]
                cv2.imwrite(str(OUT / ("zoom_%s.png" % nm)), np.concatenate(crop, 1)[:, :, ::-1])
        subprocess.run([FF, "-y", "-loglevel", "error", "-framerate", "30", "-i", str(tmp / "%03d.png"),
                        "-c:v", "libx264", "-crf", "14", "-pix_fmt", "yuv420p", str(OUT / ("lap3d_%s_2x2.mp4" % nm))], check=True)
        for f in tmp.iterdir():
            f.unlink()
        tmp.rmdir()
        print(nm, [round(p, 2) for p in ps], flush=True)


if __name__ == "__main__":
    main()
