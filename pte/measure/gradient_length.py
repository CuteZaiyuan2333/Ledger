"""序列长度与历史输入梯度(论文 C.1 协议):固定每篇文档首尾各 head/tail 个词元,只延长中间的无关填充,
总长度依次取 lengths;损失为末尾 tail_loss 个词元的平均负对数似然,对首段来源位置的输入嵌入求梯度范数。
三臂:pte(W=512)、full(全注意力,窗口 ≥ 长度)、blocked(来源段对后续位置封死的零对照)。

    python -m pte.measure.gradient_length --ckpt m.pt [--adapter a.pt] --docs docs.jsonl --filler filler.jsonl \\
        --tokenizer DIR --out grad_len.jsonl [--lengths 2048,4096,8192,16384,32768] [--arms pte,full,blocked]
docs.jsonl 每行 {"text": ...}(≥ head+tail 词元);filler.jsonl 同格式,较短长度的填充是较长填充的前缀。
"""
from __future__ import annotations

import argparse
import json
import math
import statistics

import torch

from .. import _accel
import torch.nn.functional as F


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True); ap.add_argument("--adapter", default=None)
    ap.add_argument("--docs", required=True); ap.add_argument("--filler", required=True); ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--lengths", default="2048,4096,8192,16384,32768")
    ap.add_argument("--arms", default="pte,full,blocked"); ap.add_argument("--head", type=int, default=700)
    ap.add_argument("--tail", type=int, default=700); ap.add_argument("--tail_loss", type=int, default=16)
    ap.add_argument("--window", type=int, default=512); ap.add_argument("--n", type=int, default=12)
    a = ap.parse_args()
    from transformers import AutoTokenizer
    from ..eval.qa import load_model
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    tk = AutoTokenizer.from_pretrained(a.tokenizer)
    m, cfg = load_model(a.ckpt, a.adapter, _accel.DEV, grad_ckpt=True, window=a.window)
    for p in m.parameters():
        p.requires_grad_(False)
    docs = [tk(json.loads(l)["text"], add_special_tokens=False)["input_ids"] for l in open(a.docs, encoding="utf-8")][:a.n]
    fill = []
    for l in open(a.filler, encoding="utf-8"):
        fill += tk(json.loads(l)["text"], add_special_tokens=False)["input_ids"]
    lengths = [int(x) for x in a.lengths.split(",")]; arms = a.arms.split(",")
    assert len(fill) >= max(lengths), "填充语料不够长"
    out = open(a.out, "a", encoding="utf-8")
    summary = {}
    for L in lengths:
        for arm in arms:
            cfg.window = L if arm == "full" else a.window
            cfg.doc_isolate = (arm == "blocked")
            vals = []
            for di, d in enumerate(docs):
                assert len(d) >= a.head + a.tail
                ids = d[:a.head] + fill[:L - a.head - a.tail] + d[-a.tail:]
                x = torch.tensor([ids], device=_accel.DEV)
                doc_ids = torch.tensor([[0] * a.head + [1] * (L - a.head)], device=_accel.DEV) if arm == "blocked" else None
                emb = m.embed(x).detach().float().requires_grad_(True)
                h = m(x, doc_ids=doc_ids, embeds=emb, hidden_only=True)
                lg = F.linear(h[0, L - a.tail_loss - 1:L - 1], m.out_weight()).float().log_softmax(-1)
                nll = -lg.gather(-1, x[0, L - a.tail_loss:, None]).mean()
                g, = torch.autograd.grad(nll, emb)
                gn = g[0, :a.head].norm(dim=-1)
                rec = dict(length=L, arm=arm, doc=di, nll=float(nll), g_src_mean=float(gn.mean()), g_src_max=float(gn.max()))
                out.write(json.dumps(rec) + "\n"); out.flush(); vals.append(rec["g_src_mean"])
            gm = math.exp(statistics.mean(math.log(max(v, 1e-30)) for v in vals))
            summary[(L, arm)] = gm
            print("L=%6d %-8s 来源梯度均值的几何均值 %.4e  (最大 %.3e)" % (L, arm, gm, max(vals)), flush=True)
    out.close()
    print("GRADIENT_LENGTH_DONE")


if __name__ == "__main__":
    main()
