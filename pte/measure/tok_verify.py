# -*- coding: utf-8 -*-
"""核心结论复核:「任意序列经 BPE + PTE,末尾查询以很小的图半径覆盖全部来源」(实验文档 9.5 的加长、多窗口版)。

相对 tok_radius.py 的改动:
  · 流更长:WikiText-103(约 5.4 亿字符)、i.i.d. 数字 8000 万、数字日志约 8800 万、chr21 全长;每档长度取最多 8 个互不重叠的窗口。
  · 文本另测真实 LLM 分词器(Qwen3 词表 151k、GPT-2 词表 50k,不在本域上再训练)。
  · 报告:远端来源(距离 > L/2)的平均跳数、**各窗口最大跳数的最大值**(9.5 表 9-A 记的是各窗口最大值的平均)、
    远端 > 2 / > 3 / > 12 跳的占比、V_t、键数、窗口数。
  · 分词按块流式进行,ids 以 int32 落盘(Mac 内存纪律)。
用法(Mac):PYTHONPATH=PTE python PTE/pte/measure/tok_verify.py DATA_DIR VERIFY_DIR
"""
from __future__ import annotations
import gzip, json, os, sys, time
from pathlib import Path
import numpy as np
from pte.measure.graph import r_of, hops_at

W, KMAX = 512, 4096
LENS = [2 ** e for e in (16, 18, 20, 22, 24, 26)]


def corpora(data, vdir):
    """返回 {名字: (训练文本迭代器工厂, 评测文本迭代器工厂, 种类)};文本按约 1 万字符的块产出。"""
    out = {}
    def blocks(s, n=10_000):
        return lambda: (s[i:i + n] for i in range(0, len(s), n))
    import pyarrow.parquet as pq
    fs = sorted(Path(vdir).glob("wt103_train_*.parquet"))
    if fs:
        lines = [x for f in fs for x in pq.read_table(f, columns=["text"])["text"].to_pylist()]
        txt = "".join(lines); del lines
        out["text_wt103"] = (blocks(txt[:60_000_000]), blocks(txt[60_000_000:]), "bytelevel")
    rng = np.random.default_rng(0)
    dig = (rng.integers(0, 10, 80_000_000, dtype=np.uint8) + 48).tobytes().decode()
    out["digits_iid"] = (blocks(dig[:20_000_000]), blocks(dig[20_000_000:]), "nopre")
    rows = np.cumsum(rng.normal(0, 0.01, size=(4_000_000, 3)), axis=0) + rng.normal(0, 1, size=3)
    nl = "".join("%.4f,%.4f,%.4f\n" % tuple(r) for r in rows); del rows
    out["numlog"] = (blocks(nl[:20_000_000]), blocks(nl[20_000_000:]), "nopre")
    p = os.path.join(data, "chr21.fa.gz")
    with gzip.open(p, "rt") as f:
        s = "".join(l.strip() for l in f if not l.startswith(">")).upper().replace("N", "")
    out["dna_chr21"] = (blocks(s[:15_000_000]), blocks(s[15_000_000:]), "nopre")
    return out


def get_tokenizer(scheme, train_it, kind, vdir):
    from tokenizers import Tokenizer, models, trainers, pre_tokenizers
    if scheme in ("qwen3", "gpt2"):
        return Tokenizer.from_file(os.path.join(vdir, "%s_tokenizer.json" % scheme))
    V = int(scheme.split(":")[1])
    tok = Tokenizer(models.BPE())
    if kind == "bytelevel":
        tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False); alpha = pre_tokenizers.ByteLevel.alphabet()
        from tokenizers import decoders; tok.decoder = decoders.ByteLevel()
    else:
        alpha = sorted({c for b in train_it() for c in b[:2000]})
    tr = trainers.BpeTrainer(vocab_size=V, initial_alphabet=alpha, show_progress=False, min_frequency=2)
    tok.train_from_iterator(train_it(), trainer=tr)
    return tok


def encode_stream(tok, ev_it, batch=2000):
    parts, buf = [], []
    for b in ev_it():
        buf.append(b)
        if len(buf) == batch:
            parts.append(np.fromiter((i for e in tok.encode_batch(buf, add_special_tokens=False) for i in e.ids), dtype=np.int32)); buf = []
    if buf:
        parts.append(np.fromiter((i for e in tok.encode_batch(buf, add_special_tokens=False) for i in e.ids), dtype=np.int32))
    return np.concatenate(parts)


def window(ids, s, L):
    seq = ids[s:s + L].astype(np.int64)
    r = r_of(seq, W); t = L - 1
    hop = hops_at(r, t, kmax=KMAX)[:t]
    far = hop[: t - L // 2]
    return dict(Vt=int(len(np.unique(seq))), keys=int((r[: t + 1] >= t).sum()), unreach=float((far < 0).mean()),
                mean=float(far[far > 0].mean()), max=int(far.max()), gt2=float((far > 2).mean()), gt3=float((far > 3).mean()),
                gt12=float((far > 12).mean()))


def main():
    data, vdir = sys.argv[1], sys.argv[2]
    outp = os.path.join(vdir, "verify.json")
    res = json.load(open(outp)) if os.path.exists(outp) else {}
    plan = {"text_wt103": ["qwen3", "gpt2", "bpe:16384", "bpe:65536"], "digits_iid": ["bpe:16384", "bpe:65536"],
            "numlog": ["bpe:16384", "bpe:65536"], "dna_chr21": ["bpe:16384", "bpe:65536"]}
    for name, (tr_it, ev_it, kind) in corpora(data, vdir).items():
        for sc in plan[name]:
            key = "%s|%s" % (name, sc)
            if key in res and res[key].get("done"):
                continue
            t0 = time.time()
            cache = os.path.join(vdir, "ids_%s_%s.npy" % (name, sc.replace(":", "")))
            if os.path.exists(cache):
                ids = np.load(cache)
            else:
                tok = get_tokenizer(sc, tr_it, kind, vdir)
                ids = encode_stream(tok, ev_it); np.save(cache, ids)
            nch = sum(len(b) for b in ev_it())
            row = dict(n_tokens=int(len(ids)), V=int(len(np.unique(ids))), chars_per_tok=round(nch / len(ids), 3), L={})
            print("%s: %d token,%.2f 字符/token,用到类型 %d  %.0fs" % (key, len(ids), row["chars_per_tok"], row["V"], time.time() - t0), flush=True)
            for L in LENS:
                n = min(8, len(ids) // L)
                if n == 0:
                    break
                t1 = time.time()
                ws = [window(ids, i * L, L) for i in range(n)]
                agg = {k: round(float(np.mean([w[k] for w in ws])), 5) for k in ws[0] if k != "max"}
                agg["max"] = int(max(w["max"] for w in ws)); agg["max_per_window"] = [w["max"] for w in ws]; agg["nwin"] = n
                row["L"][str(L)] = agg
                res[key] = row; json.dump(res, open(outp, "w"), ensure_ascii=False, indent=1)
                print("  L=%-9d 窗口 %d  Vt=%-7d keys=%-7d 平均 %.2f 最大 %d %s  >2: %.3f  >3: %.4f  >12: %.5f  不可达 %.4f  %.0fs" % (
                    L, n, agg["Vt"], agg["keys"], agg["mean"], agg["max"], agg["max_per_window"], agg["gt2"], agg["gt3"], agg["gt12"],
                    agg["unreach"], time.time() - t1), flush=True)
            row["done"] = True; res[key] = row; json.dump(res, open(outp, "w"), ensure_ascii=False, indent=1)
            del ids


if __name__ == "__main__":
    main()
