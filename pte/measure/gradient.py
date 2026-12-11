"""输入梯度测量:末尾读出损失对各位置输入嵌入的梯度范数,按距读出端的距离分档;
零对照(seal)把答案位对所有后续位置封死,梯度须逐位精确为 0;--relocate 把答案句搬到不同深度。
全程 fp32(注意力核内为 bf16),不使用 TF32。

    python -m pte.measure.gradient --ckpt base.pt [--adapter a.pt] --pool qa.jsonl --corpus c.jsonl \\
        --tokenizer DIR --n 12 --out grad.jsonl [--relocate 0.02,0.25,0.5,0.75] [--window W]
"""
from __future__ import annotations

import argparse
import json
import re
import time

from .. import _accel

_BOUND = re.compile(r"[。！？!?\n]|(?<![\dA-Z])\.(?!\d)")
EDGES = [0, 128, 256, 512, 1024, 2048, 3072, 4096, 6144, 8192, 10240, 12288, 14336, 16384, 1 << 20]


def _sent_span(txt, i, j):
    lo = 0
    for m in _BOUND.finditer(txt[:i]):
        lo = m.end()
    m = _BOUND.search(txt, j)
    return lo, (m.end() if m else len(txt))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True); ap.add_argument("--adapter", default=None)
    ap.add_argument("--pool", required=True); ap.add_argument("--corpus", required=True); ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--n", type=int, default=12); ap.add_argument("--maxp", type=int, default=15000)
    ap.add_argument("--relocate", default=""); ap.add_argument("--window", type=int, default=None)
    ap.add_argument("--uniq_doc", type=int, default=1); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import torch
    import torch.nn.functional as F
    from transformers import AutoTokenizer
    from ..eval.qa import HEAD, TAIL, load_model
    dev = _accel.DEV
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    tk = AutoTokenizer.from_pretrained(a.tokenizer)
    ov = dict(grad_ckpt=True)
    if a.window is not None:
        ov["window"] = a.window
    m, cfg = load_model(a.ckpt, a.adapter, dev, **ov)
    m = m.float()
    for p in m.parameters():
        p.requires_grad_(False)
    docs = [json.loads(l)["text"] for l in open(a.corpus, encoding="utf-8")]
    rows = [json.loads(l) for l in open(a.pool, encoding="utf-8")]
    hid = tk(HEAD, add_special_tokens=False)["input_ids"]; tid = tk(TAIL, add_special_tokens=False)["input_ids"]
    f = open(a.out, "a", encoding="utf-8"); t0 = time.time()

    def probe(ids, gold_ids, seal=None):
        cfg.seal = seal
        x = torch.tensor([list(ids) + list(gold_ids)], device=dev)
        emb = m.embed(x).detach().float().requires_grad_(True)
        h = m(x, embeds=emb, hidden_only=True)
        Lp = len(ids)
        lg = F.linear(h[0, Lp - 1:Lp - 1 + len(gold_ids)], m.out_weight()).log_softmax(-1)
        tgt = torch.tensor(gold_ids, device=dev)
        nll = -lg.gather(-1, tgt[:, None]).squeeze(-1).mean()
        g, = torch.autograd.grad(nll, emb)
        cfg.seal = None
        return g[0].float().norm(dim=-1), float(nll.detach())

    def one(rec, doc, gold, depth):
        enc = tk(doc, add_special_tokens=False, return_offsets_mapping=True)
        did, offs = enc["input_ids"], enc["offset_mapping"]
        qid = tk("\n" + rec["q"], add_special_tokens=False)["input_ids"]
        ids = hid + did + qid + tid
        if len(ids) > a.maxp:
            return False
        a0, a1 = rec["anchor"], rec["anchor"] + rec["alen"]
        ai = [k for k in range(len(did)) if offs[k][0] < a1 and offs[k][1] > a0]
        gid = tk(gold, add_special_tokens=False)["input_ids"]
        if not ai or not gid:
            return False
        s0, s1 = len(hid) + ai[0], len(hid) + ai[-1] + 1
        gn, nll = probe(ids, gid)
        gz, _ = probe(ids, gid, seal=(s0, s1))
        Ltot, d0, d1 = len(ids), len(hid), len(hid) + len(did)
        prof = []
        for b in range(len(EDGES) - 1):
            lo, hi = max(d0, Ltot - EDGES[b + 1]), min(d1, Ltot - EDGES[b])
            prof.append(float(gn[lo:hi].median()) if hi - lo >= 2 else None)
        doc_med = float(gn[d0:d1].median()); ans = float(gn[s0:s1].mean()); head256 = float(gn[d0:d0 + 256].median())
        zmax = float(gz[s0:s1].abs().max())
        f.write(json.dumps({"doc": rec["doc"], "depth": depth, "plen": Ltot, "dist": len(did) - ai[-1], "pos_from_start": ai[-1],
                            "doclen": len(did), "gold": gold, "nll": nll, "g_ans": ans, "g_head256": head256, "doc_med": doc_med,
                            "g_zero_max": zmax, "edges": EDGES, "prof": prof, "r_ans": ans / max(1e-30, doc_med),
                            "r_head": head256 / max(1e-30, doc_med)}, ensure_ascii=False) + "\n"); f.flush()
        print("   depth=%-5s 深度 %5.1f%%  答案位 %6.2f×  文档开头 %5.2f×  零对照 %.1e  (%.0fs)"
              % (depth, 100.0 * ai[-1] / max(1, len(did)), ans / max(1e-30, doc_med), head256 / max(1e-30, doc_med), zmax, time.time() - t0), flush=True)
        return True

    depths = [float(x) for x in a.relocate.split(",") if x.strip()] or [None]
    n_ok, seen = 0, set()
    for r in rows:
        if a.uniq_doc and r["doc"] in seen:
            continue
        if n_ok >= a.n:
            break
        base = docs[r["doc"]]; gold = base[r["anchor"]:r["anchor"] + r["alen"]].strip()
        if not gold:
            continue
        got = False
        for dep in depths:
            doc, anchor = base, r["anchor"]
            if dep is not None:
                si, sj = _sent_span(base, r["anchor"], r["anchor"] + r["alen"])
                sent, rest = base[si:sj], base[:si] + base[sj:]
                ins = int(len(rest) * dep); m2 = _BOUND.search(rest, ins); ins = m2.end() if m2 else ins
                doc = rest[:ins] + sent + rest[ins:]; anchor = ins + (r["anchor"] - si)
                if doc[anchor:anchor + r["alen"]] != base[r["anchor"]:r["anchor"] + r["alen"]]:
                    continue
            rec = dict(r); rec["anchor"] = anchor
            got = one(rec, doc, gold, dep) or got
        if got:
            n_ok += 1; seen.add(r["doc"])
    f.close()
    print("GRADIENT_DONE n=%d" % n_ok, flush=True)


if __name__ == "__main__":
    main()
