# -*- coding: utf-8 -*-
"""教师 dump(单问单答行) → 前缀共享组(psft 数据格式)。

行结构 = [模板头+文档] + [\n问句+助手模板] + [答案]。同文档行的前缀段逐 token 相同
(同 tokenizer 确定性),按问句串回查 qpool 定 doc id 分组;前缀不一致的行丢弃报数。

用法:
  python -m pte.data.mkgroups --dumps covf_0,covf_1 --qpool qpool_cov.jsonl \
      --out groups_cov.jsonl [--gmax 12]
  python -m pte.data.mkgroups --dumps /home/lyy2/s8b_full_0,... --by_prefix --out groups.jsonl   (不需 qpool,按材料前缀分组)
"""
from __future__ import annotations
import argparse, json
import numpy as np

TAIL = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dumps", required=True)
    ap.add_argument("--qpool", default=None, help="battery 同构 qa jsonl(q→doc id);不传须 --g1")
    ap.add_argument("--out", required=True)
    ap.add_argument("--tokenizer", default="/home/lyy2/qwen3_8b")
    ap.add_argument("--gmax", type=int, default=12, help="每组最多分支(超出拆新组)")
    ap.add_argument("--g1", action="store_true",
                    help="单枝直转:p=整个 prompt,b=[答案],s=[0](RL 已验证几何;实际任务/重放用)")
    ap.add_argument("--nmax", type=int, default=0, help="g1:最多取 N 行(0=全量)")
    ap.add_argument("--by_prefix", action="store_true",
                    help="不查 qpool:按材料前缀词元序列分组(前缀逐词元相同即同组);问句起点在提示末尾按换行定位")
    a = ap.parse_args()
    if a.by_prefix:
        return by_prefix(a)
    if a.g1:
        n = 0
        with open(a.out, "w", encoding="utf-8") as fo:
            for dp in a.dumps.split(","):
                base = dp if dp.startswith("/") else "/home/lyy2/dumps/" + dp
                ids = np.load(base + "/ids.npy", mmap_mode="r")
                for l in open(base + "/meta.jsonl", encoding="utf-8"):
                    if a.nmax and n >= a.nmax:
                        break
                    m = json.loads(l)
                    row = [int(x) for x in ids[m["i"]][:m["n"]]]
                    if m["plen"] >= m["n"]:
                        continue
                    fo.write(json.dumps({"p": row[:m["plen"]],
                                         "b": [row[m["plen"]:]], "s": [0]}) + "\n")
                    n += 1
        print("[mkgroups] g1 %s → %s  %d 组" % (a.dumps, a.out, n), flush=True)
        print("MKGROUPS_DONE", flush=True)
        return
    from transformers import AutoTokenizer
    tk = AutoTokenizer.from_pretrained(a.tokenizer)
    q2doc = {}
    for l in open(a.qpool, encoding="utf-8"):
        r = json.loads(l)
        q2doc[r["q"].strip()] = r["doc"]
    groups = {}          # doc -> (prefix_ids, [(branch_ids, sup0)])
    st = dict(rows=0, noq=0, mismatch=0, keep=0)
    for dp in a.dumps.split(","):
        # 🚨绝对路径要原样用:主分支原先无条件拼 "/home/lyy2/dumps/"+dp,传绝对路径
        # 就拼成 /home/lyy2/dumps//home/lyy2/dumps/... 直接 FileNotFound(--g1 分支
        # 早有这个判断,主分支漏了)。2026-08-27 深靶链在这里断过一次。
        base = dp if dp.startswith("/") else "/home/lyy2/dumps/" + dp
        ids = np.load(base + "/ids.npy", mmap_mode="r")
        for l in open(base + "/meta.jsonl", encoding="utf-8"):
            m = json.loads(l)
            st["rows"] += 1
            row = [int(x) for x in ids[m["i"]][:m["n"]]]
            plen = m["plen"]
            ptxt = tk.decode(row[:plen])
            tail0 = ptxt.rfind(TAIL)
            if tail0 < 0:
                st["noq"] += 1
                continue
            qseg = ptxt[:tail0]
            q = qseg.rsplit("\n", 1)[-1].strip()
            di = q2doc.get(q)
            if di is None:
                st["noq"] += 1
                continue
            # 前缀 = 模板头+文档 = 问句行之前的全部
            pref_txt = qseg[: len(qseg) - len(qseg.rsplit("\n", 1)[-1])]
            pref_ids = tk(pref_txt, add_special_tokens=False)["input_ids"]
            # 用 token 前缀比对(而非重分词拼接):分支 = row[len(pref):]
            if row[:len(pref_ids)] != pref_ids:
                st["mismatch"] += 1
                continue
            branch = row[len(pref_ids):]
            sup0 = plen - len(pref_ids)
            if sup0 <= 0 or sup0 >= len(branch):
                st["mismatch"] += 1
                continue
            g = groups.setdefault(di, (pref_ids, []))
            if g[0] != pref_ids:
                st["mismatch"] += 1
                continue
            g[1].append((branch, sup0))
            st["keep"] += 1
    with open(a.out, "w", encoding="utf-8") as fo:
        ng = 0
        for di, (p, brs) in groups.items():
            for s0 in range(0, len(brs), a.gmax):
                ch = brs[s0:s0 + a.gmax]
                fo.write(json.dumps({"p": p, "b": [b for b, _ in ch],
                                     "s": [s for _, s in ch]}) + "\n")
                ng += 1
    print("[mkgroups] %s | 组 %d(文档 %d) | 平均分支 %.1f" %
          (st, ng, len(groups), st["keep"] / max(1, ng)), flush=True)
    print("MKGROUPS_DONE", flush=True)


def by_prefix(a):
    """行 = [模板头+材料][问句行][助手模板 TAIL][答案]。TAIL 逐词元校验;问句起点 = TAIL 前最后一个含换行的词元:
    该词元以换行结尾则问句从下一个词元起,否则(换行与问句首字合并成一个词元)从该词元起。前缀 = 问句起点之前的全部。
    同一材料的各行前缀逐词元相同(同 tokenizer 确定性),按前缀字节哈希分组;每组至多 gmax 个分支,超出另开一组。"""
    import hashlib
    from transformers import AutoTokenizer
    tk = AutoTokenizer.from_pretrained(a.tokenizer)
    tail = tk(TAIL, add_special_tokens=False)["input_ids"]
    nl = {i for t, i in tk.get_vocab().items() if "Ċ" in t}                 # 含换行的词元(字节级 BPE 里换行写作 Ċ)
    nl_end = {i for t, i in tk.get_vocab().items() if t.endswith("Ċ")}
    groups = {}                                                              # 哈希 -> (prefix, [(branch, sup0)])
    st = dict(rows=0, badtail=0, noq=0, keep=0, empty=0)
    for dp in a.dumps.split(","):
        base = dp if dp.startswith("/") else "/home/lyy2/dumps/" + dp
        ids = np.load(base + "/ids.npy", mmap_mode="r")
        for l in open(base + "/meta.jsonl", encoding="utf-8"):
            m = json.loads(l); st["rows"] += 1
            row = np.asarray(ids[m["i"]][:m["n"]], dtype=np.int64)
            plen = m["plen"]; ta = plen - len(tail)
            if plen >= m["n"]:
                st["empty"] += 1; continue
            if ta <= 0 or row[ta:plen].tolist() != tail:
                st["badtail"] += 1; continue
            t = ta - 1
            while t > 0 and int(row[t]) not in nl:
                t -= 1
            if t <= 0:
                st["noq"] += 1; continue
            qs = t + 1 if int(row[t]) in nl_end else t
            pref = row[:qs]
            key = hashlib.sha1(pref.astype(np.int32).tobytes()).hexdigest()
            g = groups.setdefault(key, (pref.tolist(), []))
            g[1].append((row[qs:].tolist(), plen - qs))
            st["keep"] += 1
    ng = 0; nb = []
    with open(a.out, "w", encoding="utf-8") as fo:
        for key, (p, brs) in groups.items():
            for s0 in range(0, len(brs), a.gmax):
                ch = brs[s0:s0 + a.gmax]
                fo.write(json.dumps({"p": p, "b": [b for b, _ in ch], "s": [s for _, s in ch]}) + "\n")
                ng += 1; nb.append(len(ch))
    print("[mkgroups by_prefix] %s | 材料 %d | 组 %d | 每组分支 平均 %.1f" % (st, len(groups), ng, st["keep"] / max(1, ng)), flush=True)
    print("MKGROUPS_DONE", flush=True)


if __name__ == "__main__":
    main()
