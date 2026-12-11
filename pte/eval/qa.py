"""上下文问答评测:每题读取整篇材料再回答末尾的问题,贪心生成,judge 判分,逐条原始输出落盘。

    python -m pte.eval.qa --ckpt base.pt [--adapter a.pt] --battery b.jsonl --corpus c.jsonl \\
        --tokenizer DIR --out dump.jsonl [--gen 192] [--bs 8] [--window W] [--attention full] \\
        [--win_only 1] [--sink 4] [--no_ctx 1]

电池 jsonl 每行 {doc, anchor, alen, q, kind};语料 jsonl 每行 {text}。参考答案 = 材料中 [anchor, anchor+alen)。
按长度分桶、桶内尾垫合批;逐批落盘 .part 文件,可断点续跑。
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import time

import torch

from .. import _accel
from ..decode import Decoder
from ..model import load_checkpoint, load_lora_state_dict, merge_lora_
from .judge import hit2

HEAD = "<|im_start|>user\n请阅读下面这篇材料：\n"
HEAD_NOCTX = "<|im_start|>user"
TAIL = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
EOS = {151643, 151645}


def build_items(battery: str, corpus: str, tk, qmax: int = 64, maxp: int = 0, no_ctx: bool = False):
    """→ [(prompt_ids, gold, kind)]。材料整篇进提示,不裁;超过 maxp 的整题弃。"""
    docs = [json.loads(l)["text"] for l in open(corpus, encoding="utf-8")]
    hid = tk(HEAD_NOCTX if no_ctx else HEAD, add_special_tokens=False)["input_ids"]
    tid = tk(TAIL, add_special_tokens=False)["input_ids"]
    out = []
    for l in open(battery, encoding="utf-8"):
        r = json.loads(l); d = docs[r["doc"]]
        gold = d[r["anchor"]:r["anchor"] + r["alen"]].strip()
        if not gold:
            continue
        qid = tk("\n" + r["q"], add_special_tokens=False)["input_ids"]
        if len(qid) > qmax:
            continue
        ids = hid + ([] if no_ctx else tk(d, add_special_tokens=False)["input_ids"]) + qid + tid
        if maxp and len(ids) > maxp:
            continue
        out.append((ids, gold, r["kind"]))
    return out


def load_model(ckpt: str, adapter: str | None, dev, **ov):
    """检查点(+ 可选 LoRA 适配器,按适配器里的秩装载后合并)。"""
    m, cfg = load_checkpoint(ckpt, dev, torch.bfloat16, hidden_only=True, **ov)
    if adapter:
        ad = torch.load(adapter, map_location=dev, weights_only=False)
        before = m.layers[0].qkv.weight.detach().float().clone()
        load_lora_state_dict(m, ad.get("state_dict", ad)); merge_lora_(m)
        assert (m.layers[0].qkv.weight.float() - before).abs().max() > 0, "适配器合并后权重未变"
    return m.eval(), cfg


@torch.no_grad()
def generate(m, cfg, items, tk, gen: int, bs: int, budget: int = 90000, part: str | None = None, log=print):
    """→ [(gold, text, kind)],顺序同 items。"""
    done = {}
    if part and os.path.exists(part):
        for l in open(part, encoding="utf-8"):
            try:
                r = json.loads(l); done[int(r["i"])] = (r["gold"], r["gen"], r["kind"])
            except Exception:
                pass
        if done:
            log("[续跑] 已有 %d 条" % len(done))
    order = [i for i in sorted(range(len(items)), key=lambda i: len(items[i][0])) if i not in done]
    chunks, cur = [], []
    for i in order:
        Li = len(items[i][0])
        if cur and ((len(cur) + 1) * (Li + gen) > budget or len(cur) >= bs):
            chunks.append(cur); cur = []
        cur.append(i)
    if cur:
        chunks.append(cur)
    pf = open(part, "a", encoding="utf-8") if part else None
    t0 = time.time(); n = len(done)
    for ch in chunks:
        rows = [items[i][0] for i in ch]
        dec = Decoder(m, len(ch), Decoder.capacity(rows, cfg.window, gen, cfg.sink), max_pos=max(len(r) for r in rows) + gen + 8)
        logits = dec.prefill(rows)
        cur_tok = logits.argmax(-1).tolist()
        outs = [[c] for c in cur_tok]; alive = [c not in EOS for c in cur_tok]
        for _ in range(gen - 1):
            if not any(alive):
                break
            nxt = dec.step(cur_tok).argmax(-1).tolist()
            for b in range(len(ch)):
                if alive[b]:
                    outs[b].append(nxt[b])
                    if nxt[b] in EOS:
                        alive[b] = False
            cur_tok = nxt
        del dec
        for b, i in enumerate(ch):
            row = (items[i][1], tk.decode(outs[b], skip_special_tokens=True), items[i][2])
            done[i] = row
            if pf:
                pf.write(json.dumps(dict(i=i, gold=row[0], gen=row[1][:600], kind=row[2]), ensure_ascii=False) + "\n"); pf.flush()
        n += len(ch)
        log("    %d/%d  %.0fs" % (n, len(items), time.time() - t0))
    if pf:
        pf.close()
    return [done[i] for i in range(len(items))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True); ap.add_argument("--adapter", default=None)
    ap.add_argument("--battery", required=True); ap.add_argument("--corpus", required=True); ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--n", type=int, default=0)
    ap.add_argument("--gen", type=int, default=192); ap.add_argument("--bs", type=int, default=8); ap.add_argument("--budget", type=int, default=90000)
    ap.add_argument("--window", type=int, default=None); ap.add_argument("--attention", default=None, choices=[None, "pte", "full"])
    ap.add_argument("--win_only", type=int, default=None); ap.add_argument("--sink", type=int, default=None)
    ap.add_argument("--layer_rules", default=None, help="逐层读取规则,如 pte*27,full*1")
    ap.add_argument("--no_ctx", type=int, default=0); ap.add_argument("--maxp", type=int, default=0)
    a = ap.parse_args()
    from transformers import AutoTokenizer
    tk = AutoTokenizer.from_pretrained(a.tokenizer)
    items = build_items(a.battery, a.corpus, tk, maxp=a.maxp, no_ctx=bool(a.no_ctx))
    if a.n:
        items = items[:a.n]
    ov = {k: v for k, v in dict(window=a.window, attention=a.attention, win_only=(None if a.win_only is None else bool(a.win_only)), sink=a.sink).items() if v is not None}
    if a.layer_rules:
        from ..train import parse_rules
        ov["layer_rules"] = parse_rules(a.layer_rules)
    if ov.get("attention") == "full":
        raise SystemExit("全注意力臂请用 --window 大于最长提示加生成长度(同一份权重、同一解码器)")
    m, cfg = load_model(a.ckpt, a.adapter, _accel.DEV, **ov)
    print("[评测] %d 题  W=%d win_only=%s sink=%d  适配器 %s" % (len(items), cfg.window, cfg.win_only, cfg.sink, a.adapter or "无"), flush=True)
    res = generate(m, cfg, items, tk, a.gen, a.bs, a.budget, part=a.out + ".part")
    verdict = [hit2(g, t)[0] for g, t, _ in res]
    with open(a.out, "w", encoding="utf-8") as f:
        for (g, t, k), v in zip(res, verdict):
            f.write(json.dumps(dict(gold=g, kind=k, gen=t[:600], j2=v), ensure_ascii=False) + "\n")
    if os.path.exists(a.out + ".part"):
        os.remove(a.out + ".part")
    ok = sum(1 for v in verdict if v > 0); valid = sum(1 for v in verdict if v >= 0)
    print("\n=== %d/%d = %.2f%%(坏题 %d 不计)===" % (ok, valid, 100.0 * ok / max(1, valid), len(verdict) - valid))
    bk = collections.defaultdict(lambda: [0, 0])
    for (_, _, k), v in zip(res, verdict):
        if v >= 0:
            bk[k][0] += v; bk[k][1] += 1
    for k in sorted(bk, key=lambda x: -bk[x][1]):
        print("   %-8s %3d/%3d = %5.1f%%" % (k, bk[k][0], bk[k][1], 100.0 * bk[k][0] / bk[k][1]))
    print("明细 → %s" % a.out)


if __name__ == "__main__":
    main()
