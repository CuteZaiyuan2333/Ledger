# -*- coding: utf-8 -*-
"""patch 级原型码本:一个 patch(或时空块)一个 id,id 背后是原型(实验文档 9.13)。

区域向量 = YCbCr 像素(P×P×T×3,不重叠);P ≥ 16 时先 PCA 降到 d 维(线性变换不改变聚类的实质,只为算得动)。
码本 = 两级树 k-means,K = K1 × K2(叶子即扁平 id,不是元组);赋值按树下降。重建 = 原型(有损),PSNR 在 RGB 上算。
id 流:帧(块)内按 patch 行光栅,每行一个 ROW、每帧(块)一个 FRAME;另做行内 BPE(M = 16384)看图半径。
数据:3 段原片各约 300 帧;评测帧 64–127(与前几节相同),其余全部用于训练码本与 BPE。
用法(Mac):PYTHONPATH=PTE python PTE/pte/measure/mm_proto.py DATA OUT.json RENDER_DIR
"""
from __future__ import annotations
import json, os, sys, time
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
from mm_seq import load_frames, psnr, bpe_rows, flatten, radius   # noqa: E402

E0, E1 = 64, 128
CFGS = [(8, 1, 0, [1024, 4096, 16384, 65536]), (16, 1, 192, [1024, 4096, 16384, 65536]),
        (32, 1, 256, [1024, 4096, 16384]), (16, 4, 256, [1024, 4096, 16384])]
R2Y = np.array([[0.299, 0.587, 0.114], [-0.168736, -0.331264, 0.5], [0.5, -0.418688, -0.081312]], np.float32)
Y2R = np.linalg.inv(R2Y).astype(np.float32)


def patches(fr, P, T):                                   # fr [N,512,512,3] RGB → [N/T, n, n, T*P*P*3](YCbCr)
    x = fr @ R2Y.T; x[..., 1:] += 0.5
    N, S = (len(x) // T) * T, x.shape[1]; n = S // P
    x = x[:N].reshape(N // T, T, n, P, n, P, 3).transpose(0, 2, 4, 1, 3, 5, 6)
    return x.reshape(N // T, n, n, -1)


def unpatch(v, P, T):                                    # [B, n, n, D] → [B*T, S, S, 3] RGB
    B, n = v.shape[:2]
    x = v.reshape(B, n, n, T, P, P, 3).transpose(0, 3, 1, 4, 2, 5, 6).reshape(B * T, n * P, n * P, 3).copy()
    x[..., 1:] -= 0.5
    return np.clip(x @ Y2R.T, 0, 1)


def kmeans(X, K, iters=15, seed=0):
    from pte.data.tokenizers.laplace_pyramid import LapPyramid
    K = max(1, min(K, len(X)))
    return LapPyramid._kmeans(X, K, iters=iters, seed=seed, init="pp" if K <= 512 else "rand")


class Tree:
    def __init__(self, X, K1, K2):
        self.C1 = kmeans(X, K1)
        a = torch.cat([torch.cdist(X[i:i + 65536], self.C1).argmin(-1) for i in range(0, len(X), 65536)])
        self.C2, self.K2 = [], K2
        for c in range(len(self.C1)):
            Xc = X[a == c]
            self.C2.append(kmeans(Xc, min(K2, max(1, len(Xc) // 2)), seed=c) if len(Xc) else self.C1[c:c + 1])

    def assign(self, X):
        a1 = torch.cat([torch.cdist(X[i:i + 65536], self.C1).argmin(-1) for i in range(0, len(X), 65536)])
        ids = torch.empty(len(X), dtype=torch.long); rec = torch.empty_like(X)
        for c in torch.unique(a1).tolist():
            m = a1 == c; j = torch.cdist(X[m], self.C2[c]).argmin(-1)
            ids[m] = c * self.K2 + j; rec[m] = self.C2[c][j]
        return ids, rec


def rows_of(ids):                                        # ids [B, n, n] → segs
    segs = []
    for b in range(len(ids)):
        segs += [(ids[b, r].astype(np.int64), "ROW") for r in range(ids.shape[1])]
        segs.append((None, "FRAME"))
    return segs


def main():
    data, outp, rdir = sys.argv[1], sys.argv[2], Path(sys.argv[3]); rdir.mkdir(parents=True, exist_ok=True)
    res = json.load(open(outp)) if os.path.exists(outp) else {}
    vids = load_frames(1000)
    tr_fr = [np.concatenate([v[:E0], v[E1:]]) for v in vids]; ev_fr = [v[E0:E1] for v in vids]
    zoom = {}
    for P, T, d, Ks in CFGS:
        tag = "P%dT%d" % (P, T)
        t0 = time.time()
        Xtr = np.concatenate([patches(f, P, T).reshape(-1, T * P * P * 3) for f in tr_fr])
        Xev = [patches(f, P, T) for f in ev_fr]
        mu = Xtr.mean(0)
        if d:
            sub = torch.from_numpy(Xtr[np.random.default_rng(0).choice(len(Xtr), min(len(Xtr), 200_000), replace=False)] - mu)
            U = torch.linalg.eigh(sub.T @ sub)[1][:, -d:].flip(1)            # 主成分 [D, d]
            proj = lambda A: torch.from_numpy(A - mu) @ U
            back = lambda Z: (Z @ U.T).numpy() + mu
        else:
            proj = lambda A: torch.from_numpy(A - mu); back = lambda Z: Z.numpy() + mu
        Ztr = torch.cat([proj(Xtr[i:i + 200_000]) for i in range(0, len(Xtr), 200_000)])
        print("%s: 训练样本 %d,维度 %d → %d  %.0fs" % (tag, len(Ztr), Xtr.shape[1], Ztr.shape[1], time.time() - t0), flush=True)
        for K in Ks:
            key = "%s|K%d" % (tag, K)
            if key + "|M16384" in res:
                continue
            t1 = time.time()
            K1 = int(round(np.sqrt(K))); tree = Tree(Ztr, K1, K // K1)
            def enc(Xs):
                out = []
                for x in Xs:
                    B, n = x.shape[:2]; ids, rec = tree.assign(proj(x.reshape(-1, x.shape[-1])))
                    out.append((ids.numpy().reshape(B, n, n), back(rec).reshape(B, n, n, -1)))
                return out
            ev = enc(Xev)
            qs = [psnr(unpatch(rec, P, T), f[:len(rec) * T]) for (_, rec), f in zip(ev, ev_fr)]
            tr_ids = [ids for ids, _ in enc([patches(f, P, T) for f in tr_fr])]
            ev_ids = [ids for ids, _ in ev]
            used = len(np.unique(np.concatenate([x.reshape(-1) for x in tr_ids])))
            q = float(np.mean(qs)); nfr = sum(len(f) for f in ev_fr)
            zoom[(tag, K)] = [unpatch(rec[32 // T:32 // T + 1], P, T)[32 % T] for _, rec in ev]
            str_ = sum((rows_of(x) for x in tr_ids), []); sev = sum((rows_of(x) for x in ev_ids), [])
            base = K1 * (K // K1)
            for M in [0, 16384]:
                ids, unk = (flatten(sev, base), 0.0) if M == 0 else bpe_rows(str_, sev, base, M)
                tpf = len(ids) / nfr
                res["%s|M%d" % (key, M)] = dict(psnr=round(q, 3), tokens_per_frame=round(tpf, 1), used_ids=int(used), V=int(len(np.unique(ids))),
                                               unk=round(unk, 5), R=radius(ids, tpf, [1, 4, 16], 512), sec=round(time.time() - t1, 1))
                json.dump(res, open(outp, "w"), ensure_ascii=False, indent=1)
                r = res["%s|M%d" % (key, M)]
                s = " ".join("%s:%.2f(%d)/Vt%d/k%d" % (u, m["far_mean"], m["far_max"], m["Vt"], m["keys"]) for u, m in r["R"].items())
                print("%-18s PSNR %.2f tok/帧=%.0f 用到 id %d V=%d  %s  %.0fs" % ("%s|M%d" % (key, M), q, tpf, used, r["V"], s, r["sec"]), flush=True)
    import cv2
    for k, nm in enumerate(["abomb", "expedition50", "wonderful"]):
        tiles = [ev_fr[k][32]] + [z[k] for z in zoom.values()]
        labs = ["original"] + ["%s K%d" % kk for kk in zoom]
        crop = [np.repeat(np.repeat((t[128:384, 128:384] * 255).astype(np.uint8), 2, 0), 2, 1) for t in tiles]
        crop = [cv2.putText(c.copy(), l, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2) for c, l in zip(crop, labs)]
        rows = [np.concatenate(crop[i:i + 5] + [np.zeros_like(crop[0])] * (5 - len(crop[i:i + 5])), 1) for i in range(0, len(crop), 5)]
        cv2.imwrite(str(rdir / ("proto_zoom_%s.png" % nm)), np.concatenate(rows, 0)[:, :, ::-1])


if __name__ == "__main__":
    main()
