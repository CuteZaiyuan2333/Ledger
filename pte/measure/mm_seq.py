# -*- coding: utf-8 -*-
"""多模态 → 一维序列:离散化方案 × 通道摆放 × 行内 BPE,量重建质量、token 率与 PTE 读取图半径(实验文档 9.9)。

回答两个问题:
  Q1 怎样把多模态数据离散化成一维序列才高效且准确:重建质量(视频 PSNR / 音频 SNR、LSD)对 token 率
  Q2 在这条一维序列上做 BPE 能否带来图半径收敛的优势:同等内容长度(帧数 / 分钟数)下的跳数与键数

离散化(一级,只管连续 → 符号,重建一律用各 tokenizer 自己的 decode):
  视频 hq      lap_release 定版:每位置 Y8192 + Y残差8192 + Cb512 + Cr512
  视频 rgb     lap_release 回退档:RGB 3 通道 × K1024
  视频 pyr     Laplace 金字塔(PTE/pte/data/tokenizers/laplace_pyramid.py),YCbCr,在训练帧上现训码本
  音频 b20u    lap_release 定版:20 频带形状码字(K 1024–4096)+ 20 频带增益(64 档)
  音频 bNkK    N 频带 × 每带 K 的形状码本(在训练段上 k-means 现训),增益同定版 64 档
摆放(一维化,行末加 ROW、帧/句末加 FRAME,金字塔层末加 LAYER):
  pos    每个位置把各通道码字依次排开,一行放下所有通道
  row    每行只放一个通道(Y 行、Cb 行、Cr 行……依次)
  plane  每帧先放完一个通道的全部行,再放下一个通道(仅视频)
  音频的「行」= 一句之内的 1 秒(250 帧);pos 为逐帧排开全部频带的形状+增益,row 为每行一个频带
BPE(二级,只管符号序列的统计):行内训练、行内编码,合并永不跨分隔符;M = 合并次数(词表 = 基础 + M)
"""
from __future__ import annotations
import argparse, io, json, os, sys, time
from pathlib import Path
import numpy as np
import torch

REPO = Path(__file__).resolve().parents[3]
LAP = REPO / "lap_release"
torch.set_num_threads(max(1, (os.cpu_count() or 4) - 2))


def _lap():
    sys.path.insert(0, str(LAP))
    import lap_multimodal as lm, lap_tokenizer as lt
    lm.MM = LAP
    if lm.DEV == "cpu":
        lt.LapTokenizer.__init__.__defaults__ = ("exact", "cpu")
    return lm


# ══════════════════════════ 视频 ══════════════════════════
def load_frames(nper):
    import av, glob
    vids = []
    for f in sorted(glob.glob(str(REPO / "lap_demo" / "*_orig.mp4"))):
        fr = []
        with av.open(f) as c:
            for x in c.decode(video=0):
                fr.append(x.to_ndarray(format="rgb24").astype(np.float32) / 255.0)
                if len(fr) >= nper:
                    break
        vids.append(np.stack(fr))
    return vids


def psnr(a, b):
    mse = ((np.asarray(a, np.float64) - np.asarray(b, np.float64)) ** 2).reshape(len(a), -1).mean(1)
    return float(np.mean(10 * np.log10(1.0 / np.maximum(mse, 1e-12))))


def video_discretize(name, train_frames, eval_frames):
    """返回 (frames_tokens, psnr, meta):frames_tokens 是 list(每帧) of list(每个 (通道,层) 网格 [n,n] int)。
    meta = [(通道名, 层号, n, K)],顺序即 (通道,层) 的排列。"""
    if name in ("hq", "rgb"):
        lm = _lap()
        it = lm.LapImageTokenizer(mode=name)
        def enc(fr):
            return np.concatenate([it.encode(fr[i:i + 4]).cpu().numpy() for i in range(0, len(fr), 4)])
        tk_ev = enc(eval_frames)                                     # [T,16129,nt]
        rec = np.concatenate([np.asarray(it.decode(torch.from_numpy(tk_ev[i:i + 4]).int())) for i in range(0, len(tk_ev), 4)])
        q = psnr(rec, eval_frames)
        n = 127
        if name == "hq":
            meta = [("Y", 0, n, 8192), ("Y2", 0, n, 8192), ("Cb", 0, n, 512), ("Cr", 0, n, 512)]
        else:
            meta = [("R", 0, n, 1024), ("G", 0, n, 1024), ("B", 0, n, 1024)]
        def frames_of(tk):
            return [[tk[t, :, j].reshape(n, n) for j in range(tk.shape[2])] for t in range(len(tk))]
        return frames_of, enc, tk_ev, q, meta
    # 金字塔:YCbCr,Y 三层、色度两层(色度可少层),码本在训练帧上现训
    from pte.data.tokenizers.laplace_pyramid import LapPyramid, rgb_to_ycbcr, ycbcr_to_rgb
    layers = [(32, 16, 31), (16, 8, 63), (8, 4, 127)]
    Ks = [[64, 512, 4096], [64, 512], [64, 512]]
    nl = [3, 2, 2]
    pyr = LapPyramid(layers, size=512, device="cpu")
    planes = lambda fr: rgb_to_ycbcr(torch.from_numpy(np.ascontiguousarray(fr.transpose(0, 3, 1, 2))).float())
    chunks = [planes(train_frames[i:i + 8]) for i in range(0, len(train_frames), 8)]
    pyr.fit(chunks, Ks, n_layers=nl, sample_rate=0.2, verbose=False)
    def enc(fr):
        out = []
        for i in range(0, len(fr), 4):
            t = pyr.encode(planes(fr[i:i + 4]), n_layers=nl)
            out.append([x.numpy() for x in t])
        return [np.concatenate([o[c] for o in out]) for c in range(3)]        # per channel [T, sum ntok]
    tk_ev = enc(eval_frames)
    rec = []
    for i in range(0, len(eval_frames), 4):
        pl = pyr.decode([torch.from_numpy(tk_ev[c][i:i + 4]) for c in range(3)], n_layers=nl)
        rec.append(ycbcr_to_rgb(pl).clamp(0, 1).permute(0, 2, 3, 1).numpy())
    q = psnr(np.concatenate(rec), eval_frames)
    meta = []
    for c, cn in enumerate(["Y", "Cb", "Cr"]):
        for li in range(nl[c]):
            meta.append((cn, li, layers[li][2], Ks[c][li]))
    def frames_of(tk):
        T = tk[0].shape[0]; out = []
        for t in range(T):
            g = []
            for c in range(3):
                p = 0
                for li in range(nl[c]):
                    n = layers[li][2]; g.append(tk[c][t, p:p + n * n].reshape(n, n)); p += n * n
            out.append(g)
        return out
    return frames_of, enc, tk_ev, q, meta


def video_rows(frames, meta, layout):
    """frames: list of list(grid per meta) → list of (row_ids ndarray, sep) ;sep ∈ {'ROW','LAYER','FRAME'}。
    码字按 (通道,层) 错开成互不相交的类型。"""
    off = np.cumsum([0] + [m[3] for m in meta])
    layers = sorted({m[1] for m in meta})
    segs = []
    for g in frames:
        G = [g[j].astype(np.int64) + off[j] for j in range(len(meta))]
        if layout == "plane":
            for j in range(len(meta)):
                for r in range(G[j].shape[0]):
                    segs.append((G[j][r], "ROW"))
                segs.append((None, "LAYER"))
        else:
            for li in layers:
                js = [j for j, m in enumerate(meta) if m[1] == li]
                n = meta[js[0]][2]
                for r in range(n):
                    if layout == "pos":
                        segs.append((np.stack([G[j][r] for j in js], 1).reshape(-1), "ROW"))
                    else:
                        for j in js:
                            segs.append((G[j][r], "ROW"))
                if len(layers) > 1:
                    segs.append((None, "LAYER"))
        segs.append((None, "FRAME"))
    return segs, int(off[-1])


# ══════════════════════════ 音频 ══════════════════════════
def audio_utts(data, train_min, eval_min):
    import pyarrow.parquet as pq, soundfile as sf
    t = pq.read_table(os.path.join(data, "ls_dev_clean.parquet"), columns=["audio", "id"])
    order = sorted(range(t.num_rows), key=lambda i: t["id"][i].as_py())
    tr, ev, s = [], [], 0.0
    for i in order:
        w, sr = sf.read(io.BytesIO(t["audio"][i].as_py()["bytes"]))
        s += len(w) / sr
        (tr if s <= train_min * 60 else ev).append(w.astype(np.float64))
        if s > (train_min + eval_min) * 60:
            break
    return tr, ev


def band_edges(kind):
    u = [0, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16, 19, 22, 26, 30, 35, 41, 48, 56, 65]
    if kind == 20:
        return u
    if kind == 10:
        return u[::2]
    e = [0]                                            # 34:把宽 ≥2 的定版频带一分为二
    for a, b in zip(u[:-1], u[1:]):
        if b - a >= 2:
            e.append(a + (b - a) // 2)
        e.append(b)
    return e


def audio_tokenizer(name, train):
    from pte.data.tokenizers.laplace_pyramid import LapPyramid
    lm = _lap()
    at = lm.LapAudioTokenizer(vocab=LAP / "lap_audio_vocab_b20_universal.npz")
    if name == "b20u":
        return at
    nb, K = {"b20k256": (20, 256), "b20k64": (20, 64), "b34k64": (34, 64), "b10k1024": (10, 1024)}[name]
    e = band_edges(nb)
    at.edges = e
    at.bd = [torch.tensor(list(range(a0, a1)) + [65 + n for n in range(a0, a1)]) for a0, a1 in zip(e[:-1], e[1:])]
    F = torch.cat([at._coeffs(w).float() for w in train])                      # [N,130]
    g = torch.Generator().manual_seed(0)
    sel = torch.randperm(F.shape[0], generator=g)[:200_000]
    cents = []
    for bd in at.bd:
        xb = F[sel][:, bd]
        xb = xb / xb.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        cents.append(LapPyramid._kmeans(xb, K, iters=25).to(at.cents[0].dtype))
    at.cents = cents
    at.vocab_sizes = [K] * len(cents)
    return at


def lsd(x, y):
    X = torch.stft(torch.as_tensor(x).float(), 512, 128, window=torch.hann_window(512), return_complex=True).abs() ** 2
    Y = torch.stft(torch.as_tensor(y).float(), 512, 128, window=torch.hann_window(512), return_complex=True).abs() ** 2
    d = 10 * torch.log10((X + 1e-10) / (Y + 1e-10))
    return float(d.pow(2).mean(0).sqrt().mean())


def audio_rows(utts_tok, vocab, layout, seg=250):
    """utts_tok: list of (sh[L,B], gn[L,B]) → segs。类型:形状码字按频带错开,增益(64 档)接在后面也按频带错开。"""
    B = len(vocab)
    off_s = np.concatenate([[0], np.cumsum(vocab)[:-1]]).astype(np.int64)
    off_g = int(np.sum(vocab)) + 64 * np.arange(B, dtype=np.int64)
    segs = []
    for sh, gn in utts_tok:
        S = sh.astype(np.int64) + off_s[None]; G = gn.astype(np.int64) + off_g[None]
        for a in range(0, len(S), seg):
            s, g = S[a:a + seg], G[a:a + seg]
            if layout == "pos":
                segs.append((np.concatenate([s, g], 1).reshape(-1), "ROW"))
            else:
                for b in range(B):
                    segs.append((s[:, b].copy(), "ROW"))
                for b in range(B):
                    segs.append((g[:, b].copy(), "ROW"))
        segs.append((None, "FRAME"))
    return segs, int(np.sum(vocab)) + 64 * B


# ══════════════════════════ 一维化 + 行内 BPE ══════════════════════════
SEPS = ["ROW", "LAYER", "FRAME"]


def flatten(segs, base):
    out = []
    for r, s in segs:
        if r is not None:
            out.append(r)
        out.append(np.array([base + SEPS.index(s)], dtype=np.int64))
    return np.concatenate(out)


def bpe_rows(segs_tr, segs_ev, base, M):
    from tokenizers import Tokenizer, models, trainers
    ch = lambda a: "".join(map(chr, (a + 0x10000).tolist()))
    tok = Tokenizer(models.BPE(unk_token="[UNK]"))
    tr = trainers.BpeTrainer(vocab_size=base + M + 1, special_tokens=["[UNK]"], show_progress=False, min_frequency=2,
                             initial_alphabet=[chr(0x10000 + i) for i in range(base)], limit_alphabet=base)
    tok.train_from_iterator((ch(r) for r, _ in segs_tr if r is not None and len(r)), trainer=tr)
    V = tok.get_vocab_size()
    rows = [ch(r) for r, _ in segs_ev if r is not None and len(r)]
    enc = iter(tok.encode_batch(rows))
    out, ncode = [], 0
    for r, s in segs_ev:
        if r is not None and len(r):
            out.append(np.asarray(next(enc).ids, dtype=np.int64)); ncode += len(r)
        out.append(np.array([V + SEPS.index(s)], dtype=np.int64))
    ids = np.concatenate(out)
    return ids, float((ids == tok.token_to_id("[UNK]")).mean())


def radius(ids, unit_tokens, units, W):
    from pte.measure.tok_radius import measure
    from pte.measure.graph import next_occ
    gaps = next_occ(ids) - np.arange(len(ids), dtype=np.int64)
    res = {}
    for u in units:
        L = int(round(unit_tokens * u))
        if len(ids) >= L:
            res[str(u)] = measure(ids, L, W, 3, 4096, gaps)
    return res


def run(kind, data, outp, W, merges, quick):
    res = json.load(open(outp)) if os.path.exists(outp) else {}
    def save():
        json.dump(res, open(outp, "w"), ensure_ascii=False, indent=1)
    if kind == "video":
        nper = 8 if quick else 60
        vids = load_frames(nper)
        h = nper // 2
        trF = np.concatenate([v[:h] for v in vids]); evF = np.concatenate([v[h:] for v in vids])
        units = [1, 4] if quick else [1, 4, 16]
        for dname in ["hq", "rgb", "pyr"]:
            t0 = time.time()
            frames_of, enc, tk_ev, q, meta = video_discretize(dname, trF, evF)
            tk_tr = enc(trF)
            print("video %s: PSNR %.2f  %.0fs" % (dname, q, time.time() - t0), flush=True)
            for layout in ["pos", "row", "plane"]:
                st, base = video_rows(frames_of(tk_tr), meta, layout)
                se, _ = video_rows(frames_of(tk_ev), meta, layout)
                for M in [0] + merges:
                    key = "video|%s|%s|M%d" % (dname, layout, M)
                    if key in res:
                        continue
                    t0 = time.time()
                    ids, unk = (flatten(se, base), 0.0) if M == 0 else bpe_rows(st, se, base, M)
                    tpf = len(ids) / len(evF)
                    res[key] = dict(quality=dict(psnr=round(q, 3)), tokens_per_unit=round(tpf, 1), unit="frame",
                                    codes_per_unit=int(sum(m[2] ** 2 for m in meta)), V=int(len(np.unique(ids))),
                                    unk=round(unk, 5), R=radius(ids, tpf, units, W), sec=round(time.time() - t0, 1))
                    save(); report(key, res[key])
    else:
        trU, evU = audio_utts(data, 2 if quick else 10, 3 if quick else 30)
        units = [0.5, 1] if quick else [1, 4, 12]                           # 分钟
        for aname in ["b20u", "b20k256", "b20k64", "b34k64", "b10k1024"]:
            t0 = time.time()
            at = audio_tokenizer(aname, trU)
            def enc(U):
                return [tuple(np.asarray(x.cpu(), dtype=np.int64) for x in at.encode(w)) for w in U]
            tk_tr, tk_ev = enc(trU), enc(evU)
            snr_n = snr_d = 0.0; lsds = []
            for w, (sh, gn) in zip(evU, tk_ev):
                r = at.decode(torch.from_numpy(sh), torch.from_numpy(gn)).double().numpy()[: len(w)]
                w = w[: len(r)]
                snr_n += float((w ** 2).sum()); snr_d += float(((w - r) ** 2).sum()); lsds.append(lsd(w, r))
            q = dict(snr=round(10 * np.log10(snr_n / snr_d), 3), lsd=round(float(np.mean(lsds)), 3))
            secs = sum(len(w) for w in evU) / 16000
            print("audio %s: bands %d K %s  SNR %.2f LSD %.2f  %.0fs" % (aname, len(at.vocab_sizes), sorted(set(at.vocab_sizes)), q["snr"], q["lsd"], time.time() - t0), flush=True)
            for layout in ["pos", "row"]:
                st, base = audio_rows(tk_tr, at.vocab_sizes, layout)
                se, _ = audio_rows(tk_ev, at.vocab_sizes, layout)
                for M in [0] + merges:
                    key = "audio|%s|%s|M%d" % (aname, layout, M)
                    if key in res:
                        continue
                    t0 = time.time()
                    ids, unk = (flatten(se, base), 0.0) if M == 0 else bpe_rows(st, se, base, M)
                    tpm = len(ids) / (secs / 60)
                    res[key] = dict(quality=q, tokens_per_unit=round(tpm, 1), unit="minute", bands=len(at.vocab_sizes),
                                    K=sorted(set(int(k) for k in at.vocab_sizes)), V=int(len(np.unique(ids))),
                                    unk=round(unk, 5), R=radius(ids, tpm, units, W), sec=round(time.time() - t0, 1))
                    save(); report(key, res[key])


def report(key, r):
    s = " ".join("%s:%.2f(%d)/k%d" % (u, m["far_mean"] or -1, m["far_max"], m["keys"]) for u, m in r["R"].items())
    print("%-28s q=%s tok/%s=%.0f V=%d unk=%.4f  %s  %.0fs" % (key, r["quality"], r["unit"], r["tokens_per_unit"], r["V"], r["unk"], s, r["sec"]), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=["video", "audio"])
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--W", type=int, default=512)
    ap.add_argument("--merges", default="16384,65536")
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    run(a.kind, a.data, a.out, a.W, [int(x) for x in a.merges.split(",")], a.quick)


if __name__ == "__main__":
    main()
