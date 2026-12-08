# -*- coding: utf-8 -*-
"""长视频上的图半径:按影片划分训练 / 留出,把 Laplace 码字流量到千万 token 量级(实验文档 9.14)。

素材:Blender 开放电影(HF Fransferdy/blender_foundation_open_movies_compression_decompression 的 cut.zip,去片头片尾)。
训练影片(码本 + BPE):agent327、bigbunny、cam2、cam3、glass、spring;留出影片(只评测):sintel、cosmos、sprite,依次拼成一条长流。
预处理:中心裁成正方形 → INTER_AREA 缩到 256×256;帧率 > 30 时隔帧取。
tokenizer:9.10 / 9.11 的三维 Laplace(T=8 余弦,高频码本 ×1/16,低频 ×1,金字塔 Y 三层、色度两层),一维化同 9.10(每频带一行);
另做行内 BPE(M = 16384,只在训练影片上训练)。
内存:逐块编码、分段落盘;码本训练只取训练影片中等间隔抽出的 8 帧块。
用法(Mac):
  PYTHONPATH=PTE python PTE/pte/measure/mm_longvid.py encode VIDDIR OUTDIR
  PYTHONPATH=PTE python PTE/pte/measure/mm_longvid.py sweep VIDDIR OUTDIR     (更大的 BPE 词表)
  PYTHONPATH=PTE python PTE/pte/measure/mm_longvid.py measure OUTDIR
"""
from __future__ import annotations
import json, os, sys, time
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
from mm_seq import psnr, SEPS   # noqa: E402
from mm_lap3d import Lap3D, rows_of   # noqa: E402

TRAIN = ["agent327cut", "bigbunnycut", "cam2cut", "cam3cut", "glasscut", "springcut"]
EVAL = ["sintelcut", "cosmoscut", "spritecut"]
S, T, M = 256, 8, 16384


def frames(path):
    import av, cv2
    with av.open(path) as c:
        st = c.streams.video[0]; st.thread_type = "AUTO"
        step = 2 if float(st.average_rate or 30) > 31 else 1
        for i, f in enumerate(c.decode(video=0)):
            if i % step:
                continue
            a = f.to_ndarray(format="rgb24"); h, w = a.shape[:2]; m = min(h, w)
            a = a[(h - m) // 2:(h - m) // 2 + m, (w - m) // 2:(w - m) // 2 + m]
            yield cv2.resize(a, (S, S), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0


def blocks(path, every=1):
    buf, k = [], 0
    for fr in frames(path):
        buf.append(fr)
        if len(buf) == T:
            if k % every == 0:
                yield np.stack(buf)
            buf, k = [], k + 1


def encode(viddir, out):
    from tokenizers import Tokenizer, models, trainers
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    L3 = Lap3D(T, -1, 0, 0.0625, 1, size=S, nl=[3, 2, 2])
    t0 = time.time()
    tr = [L3.planes(b) for nm in TRAIN for b in blocks(os.path.join(viddir, nm + ".mp4"), every=24)]   # 约每 8 秒取一个 8 帧块
    print("训练块 %d(%d 帧)  %.0fs" % (len(tr), len(tr) * T, time.time() - t0), flush=True)
    L3.fit(tr)
    torch.save(L3.cent, out / "cent.pt")
    trt = [L3.encode_block(pl) for pl in tr]; del tr
    str_, base = rows_of(trt, L3.meta, "band")
    ch = lambda a: "".join(map(chr, (a + 0x10000).tolist()))
    tok = Tokenizer(models.BPE(unk_token="[UNK]"))
    trn = trainers.BpeTrainer(vocab_size=base + M + 1, special_tokens=["[UNK]"], show_progress=False, min_frequency=2,
                              initial_alphabet=[chr(0x10000 + i) for i in range(base)], limit_alphabet=base)
    tok.train_from_iterator((ch(r) for r, _ in str_ if r is not None and len(r)), trainer=trn)
    tok.save(str(out / "bpe.json")); V = tok.get_vocab_size()
    print("码本 + BPE 完成,base %d,BPE 词表 %d  %.0fs" % (base, V, time.time() - t0), flush=True)
    raw, bpe, info = [], [], dict(base=base, V=V, movies=[])
    for nm in EVAL:
        nfr, qs, n0r, n0b = 0, [], sum(map(len, raw)), sum(map(len, bpe))
        for b in blocks(os.path.join(viddir, nm + ".mp4")):
            pl = L3.planes(b); tk = L3.encode_block(pl)
            if nfr % 64 == 0:
                qs.append(psnr(L3.decode_block(tk), b))
            segs, _ = rows_of([tk], L3.meta, "band")
            rr = [r for r, _ in segs if r is not None]
            raw.append(np.concatenate([np.concatenate([r, [base + SEPS.index("ROW")]]) for r in rr] + [np.array([base + SEPS.index("FRAME")])]).astype(np.int32))
            enc = tok.encode_batch([ch(r) for r in rr])
            bpe.append(np.concatenate([np.concatenate([e.ids, [V + SEPS.index("ROW")]]) for e in enc] + [np.array([V + SEPS.index("FRAME")])]).astype(np.int32))
            nfr += T
        info["movies"].append(dict(name=nm, frames=nfr, psnr=round(float(np.mean(qs)), 3), raw_tokens=int(sum(map(len, raw)) - n0r),
                                   bpe_tokens=int(sum(map(len, bpe)) - n0b)))
        print(info["movies"][-1], "%.0fs" % (time.time() - t0), flush=True)
        json.dump(info, open(out / "info.json", "w"), ensure_ascii=False, indent=1)
    np.save(out / "eval_raw.npy", np.concatenate(raw)); np.save(out / "eval_bpe.npy", np.concatenate(bpe))
    print("ENCODE_DONE", flush=True)


def sweep(viddir, out, Ms=(65536, 262144), every=3):
    """更大的 BPE 词表:复用 cent.pt,在更多训练块(每 every 块取一)上训练;留出流按 ROW / FRAME 切回行,逐片重编码。"""
    from tokenizers import Tokenizer, models, trainers
    out = Path(out); info = json.load(open(out / "info.json")); base = info["base"]
    L3 = Lap3D(T, -1, 0, 0.0625, 1, size=S, nl=[3, 2, 2]); L3.cent = torch.load(out / "cent.pt")
    ch = lambda a: "".join(map(chr, (a + 0x10000).tolist()))
    t0 = time.time(); rows = []
    for nm in TRAIN:
        for b in blocks(os.path.join(viddir, nm + ".mp4"), every=every):
            segs, _ = rows_of([L3.encode_block(L3.planes(b))], L3.meta, "band")
            rows += [ch(r) for r, _ in segs if r is not None and len(r)]
    print("BPE 训练行 %d,码字 %d  %.0fs" % (len(rows), sum(map(len, rows)), time.time() - t0), flush=True)
    raw = np.load(out / "eval_raw.npy", mmap_mode="r")
    for M_ in Ms:
        tok = Tokenizer(models.BPE(unk_token="[UNK]"))
        trn = trainers.BpeTrainer(vocab_size=base + M_ + 1, special_tokens=["[UNK]"], show_progress=False, min_frequency=2,
                                  initial_alphabet=[chr(0x10000 + i) for i in range(base)], limit_alphabet=base)
        tok.train_from_iterator(iter(rows), trainer=trn); V = tok.get_vocab_size()
        out_ids, s0 = [], 0
        while s0 < len(raw):                                                         # 逐片编码,片界对齐到 FRAME 之后
            seg = np.asarray(raw[s0:s0 + 20_000_000]).astype(np.int64)
            if s0 + len(seg) < len(raw):
                seg = seg[:np.nonzero(seg == base + SEPS.index("FRAME"))[0][-1] + 1]
            sep = np.nonzero(seg >= base)[0]; st = np.concatenate([[0], sep[:-1] + 1])
            body = [seg[a:b] for a, b in zip(st, sep)]
            enc = tok.encode_batch([ch(x) for x in body])
            o = []
            for e, b in zip(enc, sep):
                o.append(np.asarray(e.ids, np.int32)); o.append(np.array([V + int(seg[b] - base)], np.int32))
            out_ids.append(np.concatenate(o)); s0 += len(seg)
        np.save(out / ("eval_bpe%d.npy" % M_), np.concatenate(out_ids))
        print("M=%d: 词表 %d,token %d  %.0fs" % (M_, V, sum(map(len, out_ids)), time.time() - t0), flush=True)


def measure_cmd(out):
    from pte.measure.tok_radius import measure, distinct_curve
    out = Path(out); info = json.load(open(out / "info.json"))
    nfr = sum(m["frames"] for m in info["movies"])
    res = {}
    kinds = sorted(p.stem[5:] for p in out.glob("eval_*.npy"))
    for kind in kinds:
        ids = np.load(out / ("eval_%s.npy" % kind)).astype(np.int64)
        tps = len(ids) / nfr * 24                                                     # 按 24 fps 折算时长
        res[kind] = dict(n_tokens=int(len(ids)), tokens_per_frame=round(len(ids) / nfr, 1),
                         D={str(k): v for k, v in distinct_curve(ids, [2 ** e for e in range(12, 30) if 2 ** e <= len(ids)]).items()}, L={})
        for e in range(16, 28, 2):
            L = 2 ** e
            if len(ids) < L:
                break
            t0 = time.time()
            starts = np.unique(np.linspace(0, len(ids) - L, 6).astype(np.int64))      # 窗口在整条流上均匀铺开(避开只落在片头)
            ws = [measure(ids[s:s + L], L, 512, 1, 4096) for s in starts]
            m = {k: (None if any(w[k] is None for w in ws) else
                     [round(float(np.mean([w[k][i] for w in ws])), 5) for i in range(len(ws[0][k]))] if isinstance(ws[0][k], list) else
                     round(float(np.mean([w[k] for w in ws])), 5)) for k in ws[0] if k != "far_max"}
            m["far_max"] = int(max(w["far_max"] for w in ws)); m["nwin"] = len(ws)
            m["seconds_at_24fps"] = round(L / tps, 1)
            res[kind]["L"][str(L)] = m
            json.dump(res, open(out / "radius.json", "w"), ensure_ascii=False, indent=1)
            print("%s L=%-9d (%.0f 秒@24fps) Vt=%d keys=%d le2=%.3f far_mean=%s far_max=%d unreach=%.4f  %.0fs" % (
                kind, L, L / tps, m["Vt"], m["keys"], m["le"][1], m["far_mean"], m["far_max"], m["far_unreach"], time.time() - t0), flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "encode":
        encode(sys.argv[2], sys.argv[3])
    elif sys.argv[1] == "sweep":
        sweep(sys.argv[2], sys.argv[3])
    else:
        measure_cmd(sys.argv[2])
