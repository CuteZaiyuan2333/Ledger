# -*- coding: utf-8 -*-
"""dump 行过滤:只保「教师答对(judge2 主张区)且未顶格」的行,产出同构 dump 目录。

    python -m pte.data.filter_dump --dump /home/lyy2/dumps/num_0 \
        --pool /home/lyy2/pool_num_s0.jsonl --out /home/lyy2/dumps/numf_0 [--gen_cap 384]
监督桥用:错误教师答案进 SFT = 教模型犯错,必须滤;顶格行答案不完整,同滤。
"""
from __future__ import annotations
import argparse, json, os

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", required=True)
    ap.add_argument("--pool", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--gen_cap", type=int, default=384)
    ap.add_argument("--tokenizer", default="/home/lyy2/qwen3_8b")
    a = ap.parse_args()
    from transformers import AutoTokenizer
    from pte.eval.judge import hit2
    tk = AutoTokenizer.from_pretrained(a.tokenizer)
    pool = [json.loads(l) for l in open(a.pool, encoding="utf-8")]
    # 🚨不可信 meta.i:general_sample 会因 maxp 丢行/重排,i 与池行序脱钩(2026-08-24
    #   实测:教师被拿去对别题 gold 判分,98% 假错)。按问题串重对齐——prompt 尾部
    #   自带问句原文,与池 q→gold 字典精确匹配;q 撞车的题弃(歧义不进训练)。
    q2g = {}
    dup = set()
    for prow in pool:
        q = prow["messages"][0]["content"].rsplit("\n", 1)[-1].strip()
        if q in q2g:
            dup.add(q)
        q2g[q] = (prow.get("gold", ""), prow.get("cat", ""))
    for q in dup:
        q2g.pop(q, None)
    ids = np.load(a.dump + "/ids.npy", mmap_mode="r")
    metas = [json.loads(l) for l in open(a.dump + "/meta.jsonl", encoding="utf-8")]
    keep, st = [], dict(rows=len(metas), cap=0, wrong=0, keep=0, nomap=0)
    for r in metas:
        glen = r["n"] - r["plen"]
        if r.get("cap") or glen >= a.gen_cap:
            st["cap"] += 1
            continue
        tail = tk.decode(np.asarray(ids[r["i"], max(0, r["plen"] - 160):r["plen"]]).tolist())
        q = tail.split("<|im_end|>")[0].rsplit("\n", 1)[-1].strip()
        if q not in q2g:
            st["nomap"] += 1
            continue
        gold, _cat = q2g[q]
        ans = tk.decode(np.asarray(ids[r["i"], r["plen"]:r["n"]]).tolist())
        if not gold or hit2(gold, ans)[0] != 1:
            st["wrong"] += 1
            continue
        keep.append(r)
        st["keep"] += 1
    os.makedirs(a.out, exist_ok=True)
    sub = np.asarray(ids[[r["i"] for r in keep]])
    np.save(a.out + "/ids.npy", sub)
    with open(a.out + "/meta.jsonl", "w", encoding="utf-8") as f:
        for j, r in enumerate(keep):
            r2 = dict(r)
            r2["i"] = j                                   # 重排后行号即新下标
            f.write(json.dumps(r2, ensure_ascii=False) + "\n")
    if os.path.exists(a.dump + "/index.json"):
        idx = json.load(open(a.dump + "/index.json"))
        idx["N"] = len(keep)
        json.dump(idx, open(a.out + "/index.json", "w"))
    print("[filter] %s: %s → 保留 %d/%d (顶格%d 教师错%d 问句失配%d)" %
          (a.dump, a.out, st["keep"], st["rows"], st["cap"], st["wrong"], st["nomap"]),
          flush=True)


if __name__ == "__main__":
    main()
