# -*- coding: utf-8 -*-
"""问题池整备:按文档分片(前缀缓存前提) + 零重叠断言(电池是测量仪器)。

    python -m pte.data.pool_qa shard --pool P.jsonl --n 4 --out /home/lyy2/pools/名
    python -m pte.data.pool_qa assert-overlap --pools a.jsonl,b.jsonl \
        [--battery /home/lyy2/qpool_heldv2_fine.jsonl --corpus /home/lyy2/corpus_clean.jsonl]

池行格式 = general_sample 直读:{"messages":[{"role":"user","content":"请阅读下面这篇材料：\\n{材料}\\n{问句}"}], ...}
分片纪律:同文档问题相邻、整篇不跨片、按问题数贪心均衡 —— 否则 vLLM 前缀缓存白开
(prefill 次数 = 问题数而不是文档数,实测差 6.5×)。
"""
from __future__ import annotations
import argparse, hashlib, json, re, sys

HEAD = "请阅读下面这篇材料：\n"
norm = lambda t: re.sub(r"\s+", "", t)[:100]


def doc_fp(content: str) -> str:
    body = content.split(HEAD, 1)[-1]
    mat = body.rpartition("\n")[0] if "\n" in body else body
    return hashlib.md5(norm(mat).encode()).hexdigest()


def cmd_shard(a):
    rows = [json.loads(l) for l in open(a.pool, encoding="utf-8")]
    by = {}
    for r in rows:
        by.setdefault(doc_fp(r["messages"][0]["content"]), []).append(r)
    groups = sorted(by.values(), key=len, reverse=True)
    shards = [[] for _ in range(a.n)]
    load = [0] * a.n
    for g in groups:
        i = load.index(min(load))
        shards[i].extend(g)          # 整篇进同一片,组内相邻
        load[i] += len(g)
    for i, sh in enumerate(shards):
        p = "%s_s%d.jsonl" % (a.out, i)
        with open(p, "w", encoding="utf-8") as f:
            for r in sh:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        nd = len({doc_fp(r["messages"][0]["content"]) for r in sh})
        print("  %s  %6d 问 / %5d 篇" % (p, len(sh), nd))
    print("[shard] 文档 %d 篇 / 问题 %d 条,均衡 %s (max/min=%.3f)"
          % (len(by), len(rows), load, max(load) / max(1, min(load))))


def cmd_qa2pool(a):
    """电池同构 qa jsonl(doc/anchor/alen/q/kind) → messages 采样池(2026-08-25 深靶用)。"""
    docs = [json.loads(l)["text"] for l in open(a.corpus, encoding="utf-8")]
    n = 0
    with open(a.out, "w", encoding="utf-8") as fo:
        for f in a.qa.split(","):
            for l in open(f, encoding="utf-8"):
                r = json.loads(l)
                d = docs[r["doc"]]
                gold = d[r["anchor"]:r["anchor"] + r["alen"]].strip()
                if not gold:
                    continue
                fo.write(json.dumps({"messages": [{"role": "user",
                         "content": HEAD + d + "\n" + r["q"]}],
                         "cat": r.get("kind", "?"), "sc": "", "gold": gold,
                         "src": r.get("src", "qa")}, ensure_ascii=False) + "\n")
                n += 1
    print("[qa2pool] %s → %s  %d 行" % (a.qa, a.out, n))


def cmd_overlap(a):
    fps = []
    for p in a.pools.split(","):
        s = {doc_fp(json.loads(l)["messages"][0]["content"]) for l in open(p, encoding="utf-8")}
        fps.append((p, s))
        print("  %-40s %6d 篇" % (p, len(s)))
    bad = 0
    for i in range(len(fps)):
        for j in range(i + 1, len(fps)):
            ov = fps[i][1] & fps[j][1]
            print("  重叠 %s ∩ %s = %d" % (fps[i][0], fps[j][0], len(ov)))
            bad += len(ov)
    if a.battery:
        docs = [json.loads(l)["text"] for l in open(a.corpus, encoding="utf-8")]
        bat = {hashlib.md5(norm(docs[json.loads(l)["doc"]]).encode()).hexdigest()
               for l in open(a.battery, encoding="utf-8")}
        for p, s in fps:
            ov = s & bat
            print("  %s ∩ 电池 = %d" % (p, len(ov)))
            bad += len(ov)
    if bad:
        raise SystemExit("[assert-overlap] 🚨重叠 %d ≠ 0,电池被污染或跨期重复 —— 拒绝放行" % bad)
    print("[assert-overlap] 零重叠认证通过")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s1 = sub.add_parser("shard")
    s1.add_argument("--pool", required=True)
    s1.add_argument("--n", type=int, default=4)
    s1.add_argument("--out", required=True)
    s2 = sub.add_parser("assert-overlap")
    s2.add_argument("--pools", required=True, help="逗号分隔")
    s2.add_argument("--battery", default="/home/lyy2/qpool_heldv2_fine.jsonl")
    s2.add_argument("--corpus", default="/home/lyy2/corpus_clean.jsonl")
    s3 = sub.add_parser("qa2pool")
    s3.add_argument("--qa", required=True, help="qa jsonl(逗号分隔)")
    s3.add_argument("--corpus", default="/home/lyy2/corpus_clean.jsonl")
    s3.add_argument("--out", required=True)
    a = ap.parse_args()
    {"shard": cmd_shard, "assert-overlap": cmd_overlap, "qa2pool": cmd_qa2pool}[a.cmd](a)


if __name__ == "__main__":
    main()
