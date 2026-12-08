# -*- coding: utf-8 -*-
"""高覆盖靶点定向出题(DeepSeek):先按槽位覆盖机制挖靶,再让模型对着靶串出题。

与 ds_qgen_num(自由出题+事后找锚)的差别:
  ①靶点先行——CPU 挖出「答案 token 类型会被后文覆盖 ≥cov 阈值」的数值串,
    题按构造绑定该串 ⟹ 锚点精确、答案唯一性由靶串在文中的唯一性预筛;
  ②内置重叠审计——生成前载入既有池的问题串集合,重复题当场丢(2026-08-24 规矩:
    先审计后采样);
  ③电池文档按 doc id 硬排除。
产出 qpool 同构 jsonl:{doc, q, anchor, alen, kind, src:"cov"}。

    python -m pte.data.qgen_cov --key sk-... --n_docs 6000 --budget 45
"""
from __future__ import annotations
import argparse, asyncio, json, random, re

import aiohttp

URL = "https://api.deepseek.com/chat/completions"
MODEL = "deepseek-chat"
PIN, POUT = 2.0 / 1e6, 8.0 / 1e6
NUM = re.compile(r"\d[\d,.:年月日%‰~\-]*\d|\d+(?:年|月|日|人|元|米|公里|噸|吨|次|個|个|名|亿|億|万|萬|%)")
CJK = re.compile(r"[一-鿿]")

P_ZH = """阅读材料,针对下面每个【目标串】各出一道事实问答题。要求:
1. 该题的唯一正确答案必须恰好是对应的目标串(答案不得是别的写法);
2. 问题自足:不出现"材料中/上文/该"这类指代,带材料里的具体锚点词(人名/机构/事件);
3. 每行一道,格式:序号|类型|问题   类型∈ 数值 日期 金额 百分比 数量
4. 若某目标串无法出成答案唯一的好题,该行输出:序号|跳过|
只输出 {k} 行。

材料:
{doc}

目标串:
{targets}"""

P_EN = """Read the material and write one factual question for EACH numbered [target] below. Rules:
1. The unique correct answer to the question must be exactly the target string;
2. Self-contained questions (no "the passage/above"), include concrete anchors (names/entities) from the material;
3. One per line, format: index|type|question   type in: number date amount percent quantity
4. If a target cannot yield a good unique-answer question, output: index|skip|
Output exactly {k} lines.

Material:
{doc}

Targets:
{targets}"""


def mine_targets(doc, tk, cov_min=0.8, kmax=6, deep=0, min_tail=8192, max_total=15500):
    """deep=0:旧行为(头6000字符内挖,唯一性/覆盖也只看头段)。
    deep=1(2026-08-25 深靶模式):挖靶仍限头6000字符(答案在头、问句在尾 ⟹ 距离=其余全文),
    但①唯一性对**全文**判②覆盖率按**全文**算③要求锚点到文末 ≥min_tail token。"""
    d = doc if deep else doc[:6000]
    enc = tk(d, add_special_tokens=False, return_offsets_mapping=True)
    ids, offs = enc["input_ids"], enc["offset_mapping"]
    if deep and len(ids) > max_total:               # 超过采样 maxp 的文档整篇跳过(不裁)
        return []
    last = {}
    for j, t in enumerate(ids):
        last[t] = j
    H = 9000 if deep else 6000            # 深靶:挖靶窗加宽(尾距门逐靶精判,不损深度)
    out = []
    for m in NUM.finditer(d[:H]):
        a0, a1 = m.span()
        s = m.group(0)
        if a1 - a0 < 2:
            continue
        if deep:
            # 长文档上全文唯一过杀(干跑:最长文档0靶)⟹窗内唯一+全文≤6次,
            # 语义唯一性交给下游教师过滤+judge2 兜底
            if d[:H].count(s) != 1 or d.count(s) > 6:
                continue
        elif d.count(s) != 1:
            continue
        ai = [j for j in range(len(ids)) if offs[j][0] < a1 and offs[j][1] > a0]
        if not ai:
            continue
        if deep and len(ids) - ai[-1] < min_tail:    # 深靶:锚点到文末 token 距离门
            continue
        cov = sum(1 for j in ai if last[ids[j]] > j) / len(ai)
        if cov >= cov_min:
            out.append((a0, a1 - a0, s, cov))
    out.sort(key=lambda x: -x[3])
    picked, seen = [], []
    for a0, al, s, cov in out:
        if any(abs(a0 - b) < 30 for b in seen):
            continue
        picked.append((a0, al, s))
        seen.append(a0)
        if len(picked) >= kmax:
            break
    return picked


async def one(sess, sem, di, doc, targets, seen_q, fo, lock, stat, key):
    tl = "\n".join("%d. [%s]" % (i + 1, s) for i, (_, _, s) in enumerate(targets))
    zh = len(CJK.findall(doc[:400])) > 60
    prompt = (P_ZH if zh else P_EN).format(k=len(targets), doc=doc[:9000], targets=tl)
    async with sem:
        try:
            async with sess.post(URL, json={"model": MODEL, "temperature": 0.4,
                    "messages": [{"role": "user", "content": prompt}]},
                    headers={"Authorization": "Bearer " + key}, timeout=aiohttp.ClientTimeout(total=180)) as r:
                j = await r.json()
        except Exception:
            stat["err"] += 1
            return
    try:
        txt = j["choices"][0]["message"]["content"]
        u = j.get("usage", {})
        stat["cost"] += u.get("prompt_tokens", 0) * PIN + u.get("completion_tokens", 0) * POUT
    except Exception:
        stat["err"] += 1
        return
    for line in txt.splitlines():
        ps = [x.strip() for x in line.split("|")]
        if len(ps) < 3 or not ps[0].rstrip(".").isdigit():
            continue
        idx = int(ps[0].rstrip(".")) - 1
        kind, q = ps[1], ps[2]
        if kind in ("跳过", "skip") or not q or idx >= len(targets):
            continue
        a0, al, s = targets[idx]
        if s in q:                                   # 答案泄漏进问题
            stat["leak"] += 1
            continue
        if len(q) < 8:
            continue
        async with lock:
            if q in seen_q:
                stat["dup"] += 1
                continue
            seen_q.add(q)
            fo.write(json.dumps({"doc": di, "q": q, "anchor": a0, "alen": al,
                                 "kind": kind, "src": "cov"}, ensure_ascii=False) + "\n")
            fo.flush()
            stat["keep"] += 1


async def amain(a):
    from transformers import AutoTokenizer
    tk = AutoTokenizer.from_pretrained(a.tokenizer)
    docs = [json.loads(l)["text"] for l in open(a.corpus, encoding="utf-8")]
    used = set()
    for f in a.exclude_docids.split(","):
        for l in open(f, encoding="utf-8"):
            used.add(json.loads(l)["doc"])
    pref = {}
    for i, d in enumerate(docs):
        pref.setdefault(d[:200], i)
    HEADT = "请阅读下面这篇材料：\n"
    for f in a.exclude_msgpools.split(","):
        for l in open(f, encoding="utf-8"):
            c = json.loads(l)["messages"][0]["content"]
            body = c[len(HEADT):] if c.startswith(HEADT) else c
            i = pref.get(body[:200])
            if i is not None:
                used.add(i)
    seen_q = set()
    for f in a.exclude_msgpools.split(","):
        for l in open(f, encoding="utf-8"):
            c = json.loads(l)["messages"][0]["content"]
            seen_q.add(c.rsplit("\n", 1)[-1].strip())
    for f in a.exclude_docids.split(","):
        for l in open(f, encoding="utf-8"):
            seen_q.add(json.loads(l)["q"].strip())
    if a.deep:
        # 深靶模式:文档可复用(只剔电池,零重叠纪律),新颖性由问题串审计保证;
        # 候选=长文档按字符降序(锚点在头部窗内,其余全文=距离,由 min_tail token 门精判)
        bat = set()
        for l in open("/home/lyy2/qpool_heldv2_fine.jsonl", encoding="utf-8"):
            bat.add(json.loads(l)["doc"])
        if a.deep_done:
            for f in a.deep_done.split(","):
                for l in open(f, encoding="utf-8"):
                    bat.add(json.loads(l)["doc"])     # 已挖过的深靶文档跳过(防重复付费)
        free = sorted((i for i in range(len(docs))
                       if i not in bat and 12000 < len(docs[i]) < 45000),
                      key=lambda i: -len(docs[i]))
    else:
        free = [i for i in range(len(docs)) if i not in used and len(docs[i]) > 600]
        random.Random(11).shuffle(free)
    print("[qgen_cov] 新文档 %d 篇,取 %d;既有问题串 %d 条入审计集" %
          (len(free), min(a.n_docs, len(free)), len(seen_q)), flush=True)
    stat = dict(cost=0.0, keep=0, dup=0, leak=0, err=0, nodoc=0)
    fo = open(a.out, "w", encoding="utf-8")
    lock = asyncio.Lock()
    sem = asyncio.Semaphore(a.conc)
    async with aiohttp.ClientSession() as sess:
        tasks, done = [], 0
        for di in free[:a.n_docs]:
            t = mine_targets(docs[di], tk, a.cov_min, kmax=a.kmax,
                             deep=a.deep, min_tail=a.min_tail)
            if len(t) < 2:
                stat["nodoc"] += 1
                continue
            tasks.append(one(sess, sem, di, docs[di], t, seen_q, fo, lock, stat, a.key))
            if len(tasks) >= 200:
                await asyncio.gather(*tasks)
                tasks = []
                done += 200
                print("[qgen_cov] 批 %d 完,keep=%d dup=%d cost=%.2f元" %
                      (done, stat["keep"], stat["dup"], stat["cost"]), flush=True)
                if stat["cost"] > a.budget:
                    print("[qgen_cov] 预算触顶,收工", flush=True)
                    break
        if tasks:
            await asyncio.gather(*tasks)
    fo.close()
    print("[qgen_cov] 完:%s" % stat, flush=True)
    print("QGEN_DONE", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="/home/lyy2/corpus_clean.jsonl")
    ap.add_argument("--exclude_docids", default="/home/lyy2/qpool_num.jsonl,/home/lyy2/qpool_heldv2_fine.jsonl")
    ap.add_argument("--exclude_msgpools", default="/home/lyy2/pool_full_s0.jsonl,/home/lyy2/pool_full_s1.jsonl,/home/lyy2/pool_full_s2.jsonl,/home/lyy2/pool_full_s3.jsonl")
    ap.add_argument("--out", default="/home/lyy2/qpool_cov.jsonl")
    ap.add_argument("--n_docs", type=int, default=6000)
    ap.add_argument("--deep", type=int, default=0,
                    help="1=深靶模式:长文档头部挖靶(距离=其余全文),文档可复用只剔电池")
    ap.add_argument("--kmax", type=int, default=6, help="每篇最多靶数(深靶用18)")
    ap.add_argument("--min_tail", type=int, default=8192,
                    help="深靶:锚点到文末最小 token 距离")
    ap.add_argument("--deep_done", default="",
                    help="深靶:已挖文档的 qpool 文件(逗号分隔),按 doc id 跳过")
    ap.add_argument("--cov_min", type=float, default=0.8)
    ap.add_argument("--conc", type=int, default=12)
    ap.add_argument("--budget", type=float, default=45.0)
    ap.add_argument("--tokenizer", default="/home/lyy2/qwen3_8b")
    ap.add_argument("--key", required=True)
    a = ap.parse_args()
    asyncio.run(amain(a))


if __name__ == "__main__":
    main()
