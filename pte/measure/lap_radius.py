# -*- coding: utf-8 -*-
"""音视频 Laplace 码字流 → PTE 读取图半径(第 9 节的多模态验证)。

流程:媒体 → Laplace tokenizer(仓库根 lap_release/,图像 YCbCr hq:每位置 y/y2/cb/cr 四个码字;
音频 20 频带:每帧 20 个形状码字 + 20 个增益码字)→ 按 patch 光栅 / 帧时间展开成因果序列 →
(可选)在本域码字流上训练 BPE → 与 tok_radius.py 同一套图测量。

流:
  video_{y,y2,cb,cr}   单通道流:帧内光栅(127×127 = 16129 位置,8×8 patch、步长 4),帧间按时间拼接
  video_ilv            四通道交织:每位置 y,y2,cb,cr 依次排开(词表按通道错开)
  audio_b{k}           第 k 频带形状码字流(250 帧/秒)
  audio_g{k}           第 k 频带增益码字流(64 档)
  audio_ilv            20 频带形状码字逐帧交织
用法(Mac):
  PYTHONPATH=PTE ~/miniconda3/bin/python PTE/pte/measure/lap_radius.py encode --data DIR
  PYTHONPATH=PTE ~/miniconda3/bin/python PTE/pte/measure/lap_radius.py measure --data DIR --out OUT.json
"""
from __future__ import annotations
import argparse, glob, io, json, os, sys, time
from pathlib import Path
import numpy as np

REPO = Path(__file__).resolve().parents[3]
LAP = REPO / "lap_release"


def _lap():
    sys.path.insert(0, str(LAP))
    import lap_multimodal as lm, lap_tokenizer as lt
    lm.MM = LAP
    if lm.DEV == "cpu":                       # lap_tokenizer 默认 device="cuda",Mac 上改 CPU
        lt.LapTokenizer.__init__.__defaults__ = ("exact", "cpu")
    return lm


def encode_video(data, max_frames):
    import av
    lm = _lap()
    it = lm.LapImageTokenizer(mode="hq")
    out = {}
    for f in sorted(glob.glob(str(REPO / "lap_demo" / "*_orig.mp4"))):
        name = Path(f).stem.split("_")[0]
        frames = []
        with av.open(f) as c:
            for fr in c.decode(video=0):
                a = fr.to_ndarray(format="rgb24")
                if a.shape[:2] != (512, 512):
                    import cv2
                    a = cv2.resize(a, (512, 512), interpolation=cv2.INTER_AREA)
                frames.append(a.astype(np.float32) / 255.0)
                if len(frames) >= max_frames:
                    break
        toks = []
        t0 = time.time()
        for i in range(0, len(frames), 4):
            toks.append(it.encode(np.stack(frames[i:i + 4])).cpu().numpy())
        tk = np.concatenate(toks)                     # [T, 16384, 4]
        print("video %s: %d frames → %s  %.0fs" % (name, len(frames), tk.shape, time.time() - t0), flush=True)
        out[name] = tk.astype(np.int32)
    np.savez_compressed(os.path.join(data, "lap_video_tokens.npz"), **out)


def encode_audio(data, max_hours):
    import pyarrow.parquet as pq, soundfile as sf
    lm = _lap()
    at = lm.LapAudioTokenizer(vocab=LAP / "lap_audio_vocab_b20_universal.npz")
    t = pq.read_table(os.path.join(data, "ls_dev_clean.parquet"), columns=["audio", "speaker_id", "chapter_id", "id"])
    rows = sorted(range(t.num_rows), key=lambda i: t["id"][i].as_py())          # 按 说话人-章节-句 顺序,章节内连续
    sh_all, gn_all, secs = [], [], 0.0
    t0 = time.time()
    for i in rows:
        wav, sr = sf.read(io.BytesIO(t["audio"][i].as_py()["bytes"]))
        assert sr == 16000
        sh, gn = at.encode(wav.astype(np.float64))
        sh_all.append(np.asarray(sh.cpu() if hasattr(sh, "cpu") else sh, dtype=np.int32))
        gn_all.append(np.asarray(gn.cpu() if hasattr(gn, "cpu") else gn, dtype=np.int32))
        secs += len(wav) / sr
        if secs > max_hours * 3600:
            break
    sh = np.concatenate(sh_all); gn = np.concatenate(gn_all)
    print("audio: %.2f h, %d frames, shape %s, vocab %s  %.0fs" % (secs / 3600, len(sh), sh.shape, at.vocab_sizes, time.time() - t0), flush=True)
    np.savez_compressed(os.path.join(data, "lap_audio_tokens.npz"), shape=sh, gain=gn,
                        vocab=np.array(at.vocab_sizes))


def bpe_codes(tr, ev, base, V):
    """在整数码字流上训练 BPE:码字 c 映射为字符 U+10000+c,不做预切分。"""
    from tokenizers import Tokenizer, models, trainers
    ch = lambda a: "".join(chr(0x10000 + int(c)) for c in a)
    chunks = lambda s, n=10_000: [s[i:i + n] for i in range(0, len(s), n)]
    tok = Tokenizer(models.BPE(unk_token="[UNK]"))
    tr_ = trainers.BpeTrainer(vocab_size=V + 1, special_tokens=["[UNK]"], show_progress=False, min_frequency=2,
                              initial_alphabet=[chr(0x10000 + i) for i in range(base)], limit_alphabet=base)
    tok.train_from_iterator(chunks(ch(tr)), trainer=tr_)
    ids = np.fromiter((i for e in tok.encode_batch(chunks(ch(ev))) for i in e.ids), dtype=np.int64)
    unk = tok.token_to_id("[UNK]")
    return ids, float((ids == unk).mean()), len(ev) / len(ids)


def streams(data):
    """返回 {名字: (训练段, 评测段, 基础词表大小)};训练段用于 BPE,评测段量图。"""
    out = {}
    v = np.load(os.path.join(data, "lap_video_tokens.npz"))
    K = {"y": 8192, "y2": 8192, "cb": 512, "cr": 512}
    for ci, cn in enumerate(["y", "y2", "cb", "cr"]):
        tr, ev = [], []
        for name in v.files:
            s = v[name][:, :, ci].reshape(-1)
            h = (v[name].shape[0] // 2) * v[name].shape[1]
            tr.append(s[:h]); ev.append(s[h:])
        out["video_" + cn] = (np.concatenate(tr), np.concatenate(ev), K[cn])
    off = np.array([0, 8192, 16384, 16896])
    tr, ev = [], []
    for name in v.files:
        s = (v[name] + off[None, None, :]).reshape(-1)
        h = (v[name].shape[0] // 2) * v[name].shape[1] * 4
        tr.append(s[:h]); ev.append(s[h:])
    out["video_ilv"] = (np.concatenate(tr), np.concatenate(ev), 17408)
    a = np.load(os.path.join(data, "lap_audio_tokens.npz"))
    sh, gn, voc = a["shape"], a["gain"], a["vocab"]
    h = len(sh) // 2
    for b in (0, 5, 10, 19):
        out["audio_b%d" % b] = (sh[:h, b], sh[h:, b], int(voc[b]))
    out["audio_g10"] = (gn[:h, 10], gn[h:, 10], 64)
    offs = np.concatenate([[0], np.cumsum(voc)[:-1]])
    ilv = (sh + offs[None, :]).reshape(-1)
    out["audio_ilv"] = (ilv[: h * 20], ilv[h * 20:], int(voc.sum()))
    return out


def measure_all(data, outp, W, lens, nwin, only, bpe_plan):
    from pte.measure.tok_radius import measure, t_cc, distinct_curve
    from pte.measure.graph import next_occ
    res = json.load(open(outp)) if os.path.exists(outp) else {}
    for name, (tr, ev, base) in streams(data).items():
        if only and name not in only.split(","):
            continue
        schemes = ["raw"] + ["bpe:%d" % m for m in bpe_plan.get(name, [])]
        for sc in schemes:
            key = "%s|%s|W%d" % (name, sc, W)
            if key in res:
                continue
            t0 = time.time()
            if sc == "raw":
                ids, unk, cpt = ev.astype(np.int64), 0.0, 1.0
            else:
                ids, unk, cpt = bpe_codes(tr, ev, base, int(sc.split(":")[1]))
            gaps = next_occ(ids) - np.arange(len(ids), dtype=np.int64)
            row = dict(base=base, V=int(len(np.unique(ids))), n_tokens=int(len(ids)), codes_per_tok=round(cpt, 3),
                       unk=round(unk, 5), T_cc=round(t_cc(ids), 1), L={},
                       D={str(k): v for k, v in distinct_curve(ids, [2 ** e for e in range(4, 24) if 2 ** e <= len(ids)]).items()})
            for L in lens:
                if len(ids) >= L * 2:
                    row["L"][str(L)] = measure(ids, L, W, nwin, 4096, gaps)
            row["sec"] = round(time.time() - t0, 1)
            res[key] = row
            json.dump(res, open(outp, "w"), ensure_ascii=False, indent=1)
            for L, m in row["L"].items():
                print("%-10s %-10s V=%-6d c/t=%-5.2f L=%-8s Vt=%-6d keys=%-6d le2=%.3f far_mean=%s far_max=%d fail2 pred=%s emp=%.3f" % (
                    name, sc, row["V"], cpt, L, m["Vt"], m["keys"], m["le"][1], m["far_mean"], m["far_max"],
                    "%.3f" % m["pred_fail2"] if m["pred_fail2"] is not None else "-", m["emp_fail2_far"]), flush=True)


BPE_PLAN = {"video_y": [16384, 32768, 65536], "video_cb": [1024, 4096, 16384],
            "audio_b0": [4096, 16384, 65536], "audio_b10": [4096, 16384, 65536],
            "audio_g10": [256, 1024, 4096], "audio_ilv": [65536, 131072]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["encode", "measure"])
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="")
    ap.add_argument("--what", default="video,audio")
    ap.add_argument("--max_frames", type=int, default=300)
    ap.add_argument("--max_hours", type=float, default=6.0)
    ap.add_argument("--W", type=int, default=512)
    ap.add_argument("--lens", default="16384,65536,262144,1048576")
    ap.add_argument("--nwin", type=int, default=3)
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    if a.cmd == "encode":
        if "video" in a.what:
            encode_video(a.data, a.max_frames)
        if "audio" in a.what:
            encode_audio(a.data, a.max_hours)
    else:
        measure_all(a.data, a.out, a.W, [int(x) for x in a.lens.split(",")], a.nwin, a.only, BPE_PLAN)


if __name__ == "__main__":
    main()
