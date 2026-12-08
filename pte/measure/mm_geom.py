# -*- coding: utf-8 -*-
"""离散化几何扫描:分辨率 × 色度层数 × Y 最细层,看 token / 帧与 PSNR 的折中(实验文档 9.11)。

每种几何跑两个 tokenizer(都在 mm_lap3d.Lap3D 上):
  3D = 9.10 最优配置(T=8,余弦时间基,高频码本 ×1/16,低频码本 ×dck)
  2D = T=1(逐帧金字塔,对照)
256 分辨率用 INTER_AREA 降采样;码本样本数随位置数降为 1/4,低频码本倍数 dck 相应从 4 降到 1(每码字样本数与 512 时相当)。
PSNR 两种:native = 与同分辨率原片比;at512 = 双三次上采样回 512 后与原片比(含分辨率损失)。
用法(Mac):PYTHONPATH=PTE python PTE/pte/measure/mm_geom.py DATA OUT.json
"""
from __future__ import annotations
import json, os, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from mm_seq import load_frames, psnr, bpe_rows, flatten, radius   # noqa: E402
from mm_temporal import NPER, H   # noqa: E402
from mm_lap3d import Lap3D, rows_of   # noqa: E402

GEOMS = [(512, (3, 2, 2)), (512, (3, 1, 1)), (512, (2, 1, 1)), (256, (3, 2, 2)), (256, (3, 1, 1)), (256, (2, 1, 1))]


def resize(fr, s):
    import cv2
    if fr.shape[1] == s:
        return fr
    interp = cv2.INTER_AREA if s < fr.shape[1] else cv2.INTER_CUBIC
    return np.stack([cv2.resize(f, (s, s), interpolation=interp) for f in fr])


def main():
    data, outp = sys.argv[1], sys.argv[2]
    merges = [0, 16384, 65536]
    res = json.load(open(outp)) if os.path.exists(outp) else {}
    vids0 = load_frames(NPER)
    for size, nl in GEOMS:
        vids = [resize(v, size) for v in vids0]
        for tk, (T, tau, hik, dck) in {"3D": (8, -1, 0.0625, 4 if size == 512 else 1), "2D": (1, 0, 1, 1)}.items():
            name = "%d|Y%dC%d|%s" % (size, nl[0], nl[1], tk)
            if "q|" + name in res:
                continue
            t0 = time.time()
            L3 = Lap3D(T, tau, 0, hik, dck, size=size, nl=list(nl))
            L3.fit(sum((L3.blocks_of(v[:H]) for v in vids), []))
            tr = [L3.encode_block(b) for v in vids for b in L3.blocks_of(v[:H])]
            ev, qn, q5 = [], [], []
            for v, v0 in zip(vids, vids0):
                bl = [L3.encode_block(b) for b in L3.blocks_of(v[H:])]
                ev += bl
                rec = np.concatenate([L3.decode_block(t) for t in bl])
                qn.append(psnr(rec, v[H:])); q5.append(psnr(np.clip(resize(rec, 512), 0, 1), v0[H:]))
            nfr = len(vids) * (NPER - H)
            raw = sum(x.size for t in ev for x in t) / nfr
            q = dict(psnr_native=round(float(np.mean(qn)), 3), psnr_at512=round(float(np.mean(q5)), 3), raw_tokens_per_frame=round(raw, 1),
                     sec=round(time.time() - t0))
            res["q|" + name] = q
            print("%s: PSNR native %.2f / at512 %.2f  原始码字/帧 %.0f  %.0fs" % (name, q["psnr_native"], q["psnr_at512"], raw, q["sec"]), flush=True)
            (str_, base), (sev, _) = rows_of(tr, L3.meta, "band"), rows_of(ev, L3.meta, "band")
            for M in merges:
                key = "%s|M%d" % (name, M)
                t1 = time.time()
                ids, unk = (flatten(sev, base), 0.0) if M == 0 else bpe_rows(str_, sev, base, M)
                tpf = len(ids) / nfr
                res[key] = dict(tokens_per_frame=round(tpf, 1), V=int(len(np.unique(ids))), unk=round(unk, 5),
                                R=radius(ids, tpf, [1, 4, 16], 512), sec=round(time.time() - t1, 1))
                json.dump(res, open(outp, "w"), ensure_ascii=False, indent=1)
                r = res[key]
                s = " ".join("%s:%.2f(%d)/Vt%d/k%d" % (u, m["far_mean"], m["far_max"], m["Vt"], m["keys"]) for u, m in r["R"].items())
                print("%-22s tok/帧=%.0f V=%d  %s  %.0fs" % (key, tpf, r["V"], s, r["sec"]), flush=True)


if __name__ == "__main__":
    main()
