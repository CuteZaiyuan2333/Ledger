# -*- coding: utf-8 -*-
"""全深度覆盖出题(DeepSeek):靶点按文档深度分段均匀取,不再只卡在头部。

🚨**为什么要另起一个**:`qgen_cov` 的挖靶窗和送模型的切片都写死在头部
(`mine_targets` 只扫 `d[:9000]`、`one()` 只发 `doc[:9000]`)⟹ 产出的题**答案深度
中位仅 2.8%**。后果有两层:
  ①训练数据里「答案在中后段」的样本几乎没有;
  ②评测/探针里「距读出端远」与「在文档开头」共线,梯度实验因此报废过一轮
    (见 memory: gradient-position-curve)。

本工具把文档按深度切成 nband 段,**每段各挖 kper 个靶**,出题时只把**该段前后各
win 字符**发给模型(省 token 且让问题贴着靶),唯一性仍对**全文**判。
产出 qpool 同构 jsonl:{doc, q, anchor, alen, kind, src:"span", depth}。

    python -m pte.data.qgen_span --key sk-... --docs_min 12000 --n_docs 400 --budget 4
"""
from __future__ import annotations
import argparse, asyncio, json, random, re

import aiohttp

URL = "https://api.deepseek.com/chat/completions"
MODEL = "deepseek-chat"
PIN, POUT = 2.0 / 1e6, 8.0 / 1e6      # 🚨单位是**人民币**(deepseek-chat ¥2/¥8 每百万 token),
# 不是美元 —— 我按美元读过一轮,把 ¥0.66 读成 $0.66≈¥4.8,预算估小了 7 倍。
# 🚨日期必须整体吃掉:旧式 `[...]*\d` 结尾强制数字,把「2013年3月29日」截成
# 「2013年3月29」(丢"日")、「7月24日」截成「7月24」—— 干跑 10 条抽检里 2 条中招。
# 🚨英文日期同理,且这一族是「坏题」的最大来源:人工裁决 6 条坏题里 3 条是
# 「January 13, 2006」只取 13、「12 July 2000」只取 2000、「October 1966」只取 1966,
# 于是问句问的是别的事、gold 却是某个日期的碎片。
_MON = r"(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*"
_UNIT = r"(?:年|月|日|号|人|元|米|公里|噸|吨|次|個|个|名|亿|億|万|萬|%)"
NUM = re.compile(
    _MON + r"\s+\d{1,2}(?:st|nd|rd|th)?,?\s+\d{4}|"      # January 13, 2006
    r"\d{1,2}\s+" + _MON + r"\s+\d{4}|"                   # 12 July 2000
    + _MON + r"\s+\d{4}|" + _MON + r"\s+\d{1,2}(?:st|nd|rd|th)?|"
    r"\d{4}年\d{1,2}月\d{1,2}[日号]|\d{1,2}月\d{1,2}[日号]|\d{4}年\d{1,2}月|"
    r"\d[\d,.:%‰~\-]*\d" + _UNIT + r"?|\d+" + _UNIT)

_TPL = re.compile(r"^\s*(?:dollars|USD|constant|prices|inflation)\b", re.I)


def num_bound_ok(doc, a0, a1):
    """靶串边界体检 —— 相邻字符说明这个数是更大单位的碎片。

    🚨人工裁决出的坏题有一半死在这里,不是语义问题是**挖靶挖断了**:
    `1980s`→取到 1980(问句问的是哪一年)、`December 25th`→取到 25(问句问票房百万)、
    `episodes 14–18`→取到 18(问句问主题曲数量)。这三条唯一性/类型/泄漏三关全过。
    """
    pre = doc[a0 - 1] if a0 else " "
    post = doc[a1] if a1 < len(doc) else " "
    if pre.isdigit() or pre in "-\u2013\u2014/.,:":
        return False                      # 范围/小数/千分位/比例的右半截
    if post.isdigit() or (post.isascii() and post.isalpha()):
        return False                      # 1980s / 25th —— 数被截成更长词/数的前缀
        # 🚨只拦 ASCII 字母:`str.isalpha()` 对汉字也是 True,不加 isascii 会把
        # 「97.88%为中小型企业」「2010年8月开始」这类中文靶全部误杀(干跑当场抓到)。
    if post in "-\u2013\u2014/:":
        return False                      # 范围/比例的左半截
    if _TPL.match(doc[a1:a1 + 14]):
        return False                      # 「(in 2019 dollars)」维基人口模板
    return True


CJK = re.compile(r"[一-鿿]")


def _locate(hay, needle):
    """在 hay 里定位 needle,容忍空白差异 → (start, end) 或 None。"""
    if len(needle) < 8:
        return None
    hm, hc = [], []
    for i, ch in enumerate(hay):
        if not ch.isspace():
            hc.append(ch)
            hm.append(i)
    nc = "".join(ch for ch in needle if not ch.isspace())
    if not nc:
        return None
    j = "".join(hc).find(nc)
    if j < 0:
        return None
    return hm[j], hm[j + len(nc) - 1] + 1


def evidence_ok(exc, lo, ev, a0, a1):
    """模型回抄的证据句必须逐字来自节选,且靶点必须落在这句里。

    🚨这条拦的是「模型出的题与配给它的靶串没绑定」——人工裁决实测:问 Tuninter 1153
    的燃油量而 gold 取自另一段「12 July 2000」;问票房多少百万而 gold 是「December
    25th」的 25。这类题唯一性/类型/泄漏三关全过,词面重叠也拦不住(试过覆盖率判据,
    坏题 0.00-0.67、好题 0.24-1.00 完全重叠)。**要求回抄证据句才是真绑定检查**:
    模型若在写别的事,抄出来的句子里就没有那个靶点。
    """
    r = _locate(exc, ev)
    if r is None:
        return False
    return lo + r[0] <= a0 and a1 <= lo + r[1]


P_ZH = """阅读下面这段材料节选,针对每个【目标串】各出一道事实问答题。要求:
1. 该题的唯一正确答案必须恰好是对应的目标串(不得是别的写法、别的单位);
2. 问题自足:不出现"材料中/上文/这段/该"这类指代,必须带节选里的具体锚点词(人名/机构/事件/年份);
3. 问句的疑问词要与答案同型:问"多少钱"答金额、问"哪一年"答年份、问"几个"答计数;
4. 每行一道,格式:序号|类型|问题|证据句
   其中【证据句】必须是节选里**逐字照抄**的、能证明该答案的那一整句(含目标串本身);
   类型∈ 数值 日期 金额 百分比 数量
5. 若某目标串出不成答案唯一的好题,该行输出:序号|跳过||
只输出 {k} 行,不要解释。

材料节选:
{doc}

目标串:
{targets}"""

P_EN = """Read this excerpt and write one factual question for EACH numbered [target]. Rules:
1. The unique correct answer must be exactly the target string (not a variant or different unit);
2. Self-contained (no "the passage/this excerpt"); include concrete anchors (names/entities/years) from the excerpt;
3. The question word must match the answer type: "how much"->amount, "which year"->year, "how many"->count;
4. One per line, format: index|type|question|evidence
   [evidence] must be the ONE full sentence copied VERBATIM from the excerpt that
   proves the answer (it must contain the target string itself);
   type in: number date amount percent quantity
5. If a target cannot yield a unique-answer question, output: index|skip||
Output exactly {k} lines, no commentary."""


def mine_by_depth(doc, tk, nband=5, kper=2, cov_min=0.0, max_total=32000):
    """按文档深度均匀挖靶 → [(char_start, char_len, string, depth_frac)]。

    ⚠`max_total` 是**文档 token 上限**,不是提示上限 —— 本工具只把靶点前后 win 字符
    发给出题模型,文档多长都不进 prompt。旧值 15500 是从 qgen_cov 继承的,把可用长文
    砍掉一多半(27.6k-35.7k 字符 ≈1500 篇 → 放宽到 32k token 后 ≈2900 篇);8B SFT 早
    已验过 38.6k token 样本零截断,没有必要卡在 15500。

    与 qgen_cov.mine_targets 的差别只有一条:**靶点在 nband 个深度段里各取 kper 个**,
    而不是全部挤在头 9000 字符。唯一性判据仍是全文(窗内唯一 + 全文 ≤6 次)。
    """
    enc = tk(doc, add_special_tokens=False, return_offsets_mapping=True)
    ids, offs = enc["input_ids"], enc["offset_mapping"]
    if len(ids) > max_total:
        return []
    last = {}
    for j, t in enumerate(ids):
        last[t] = j
    picked = []
    for b in range(nband):
        lo_c = int(len(doc) * b / nband)
        hi_c = int(len(doc) * (b + 1) / nband)
        cand = []
        for m in NUM.finditer(doc[lo_c:hi_c]):
            a0, a1 = m.start() + lo_c, m.end() + lo_c
            s = m.group(0)
            # 唯一性收紧到全文 ≤2 次(旧 ≤6:抽检里 4 次/6 次的靶都出了歧义题)
            if a1 - a0 < 2 or doc.count(s) > 2 or doc[lo_c:hi_c].count(s) != 1:
                continue
            if not num_bound_ok(doc, a0, a1):
                continue
            ai = [j for j in range(len(ids)) if offs[j][0] < a1 and offs[j][1] > a0]
            if not ai:
                continue
            cov = sum(1 for j in ai if last[ids[j]] > j) / len(ai)
            if cov >= cov_min:
                cand.append((a0, a1 - a0, s, (b + 0.5) / nband, cov))
        cand.sort(key=lambda x: -x[4])
        got = []
        for a0, al, s, dep, _ in cand:
            if any(abs(a0 - x) < 60 for x in got):
                continue
            picked.append((a0, al, s, dep))
            got.append(a0)
            if len(got) >= kper:
                break
    return picked


async def one(sess, sem, di, doc, targets, seen_q, fo, lock, stat, key, win):
    """targets 属同一深度段 ⟹ 只发该段前后 win 字符的节选,省 token 且问题贴着靶。"""
    lo = max(0, min(t[0] for t in targets) - win)
    hi = min(len(doc), max(t[0] + t[1] for t in targets) + win)
    exc = doc[lo:hi]
    zh = len(CJK.findall(exc[:400])) > 60
    tl = "\n".join("%d. [%s]" % (i + 1, t[2]) for i, t in enumerate(targets))
    body = (P_ZH.format(k=len(targets), doc=exc, targets=tl) if zh else
            P_EN.format(k=len(targets)) + "\n\nExcerpt:\n" + exc + "\n\nTargets:\n" + tl)
    async with sem:
        for _ in range(3):
            try:
                async with sess.post(URL, json={"model": MODEL, "temperature": 0.3,
                                                "messages": [{"role": "user", "content": body}]},
                                     headers={"Authorization": "Bearer " + key},
                                     timeout=aiohttp.ClientTimeout(total=240)) as rp:
                    js = await rp.json()
                break
            except Exception:
                await asyncio.sleep(3)
        else:
            return
    try:
        txt = js["choices"][0]["message"]["content"]
        u = js.get("usage", {})
        stat["cost"] += u.get("prompt_tokens", 0) * PIN + u.get("completion_tokens", 0) * POUT
    except Exception:
        return
    out = []
    for ln in txt.strip().split("\n"):
        p = ln.split("|")
        if len(p) < 3:
            continue
        try:
            idx = int(re.sub(r"\D", "", p[0]) or 0) - 1
        except ValueError:
            continue
        kind, q, ev = p[1].strip(), p[2].strip(), "|".join(p[3:]).strip()
        if not (0 <= idx < len(targets)) or kind in ("跳过", "skip") or len(q) < 8:
            continue
        a0, al, s, dep = targets[idx]
        qn = re.sub(r"\s", "", q)
        if qn in seen_q or s in q:            # 重复题 / 答案泄漏进问题
            continue
        # 问答类型不符当场毙(复用今天从人工裁决反推的检测器:问 month and year 而
        # gold 只有年份、问百分比而 gold 无比例、gold 复述问句…… 抽检 10 条里 1 条中招)
        from pte.data.battery import badgold_reason
        if badgold_reason(q, s):
            stat["killed"] = stat.get("killed", 0) + 1
            continue
        if not evidence_ok(exc, lo, ev, a0, a0 + al):
            stat["noev"] = stat.get("noev", 0) + 1
            continue
        seen_q.add(qn)
        out.append({"doc": di, "q": q, "anchor": a0, "alen": al,
                    "kind": kind, "src": "span", "depth": round(dep, 3),
                    "ev": ev})   # 证据句留档:建 SFT 目标(ansfirst 格式)要用
    async with lock:
        for r in out:
            fo.write(json.dumps(r, ensure_ascii=False) + "\n")
        fo.flush()
        stat["n"] += len(out)


def _cluster(tg, win, span_max=3000):
    """把靶点按位置聚成组,组内跨度 ≤span_max ⟹ 一次调用一段紧凑节选。"""
    out, cur = [], []
    for t in tg:
        if cur and t[0] + t[1] - cur[0][0] > span_max:
            out.append(cur)
            cur = []
        cur.append(t)
    if cur:
        out.append(cur)
    return out


async def run(a):
    from transformers import AutoTokenizer
    tk = AutoTokenizer.from_pretrained(a.tokenizer)
    docs = [json.loads(l)["text"] for l in open(a.corpus, encoding="utf-8")]
    ban = set()
    for p in a.exclude:
        for l in open(p, encoding="utf-8"):
            ban.add(json.loads(l)["doc"])
    seen_q = set()
    for p in a.seen:
        try:
            for l in open(p, encoding="utf-8"):
                seen_q.add(re.sub(r"\s", "", json.loads(l)["q"]))
        except FileNotFoundError:
            pass
    print("[span] 排除文档 %d 篇;已见问题 %d 条" % (len(ban), len(seen_q)), flush=True)
    cand = [(i, d) for i, d in enumerate(docs)
            if i not in ban and a.docs_min <= len(d) <= a.docs_max]
    random.Random(7).shuffle(cand)
    cand = cand[:a.n_docs]
    print("[span] 候选长文档 %d 篇(字符 %d-%d)" % (len(cand), a.docs_min, a.docs_max), flush=True)
    fo = open(a.out, "a", encoding="utf-8")
    sem = asyncio.Semaphore(a.conc)
    lock = asyncio.Lock()
    stat = {"n": 0, "cost": 0.0, "killed": 0, "noev": 0}
    async with aiohttp.ClientSession() as sess:
        tasks = []
        for di, d in cand:
            tg = mine_by_depth(d, tk, a.nband, a.kper, a.cov_min, a.max_tok)
            if not tg:
                continue
            # 🚨按**邻近度**分组,不按深度段:同段的两个靶在 73k 字符的文档里可能隔上万
            # 字符,而节选取 [min-win, max+win] ⟹ prompt 撑到 1.3 万字符,单次成本翻 5 倍。
            for ts in _cluster(sorted(tg), a.win):
                tasks.append(one(sess, sem, di, d, ts, seen_q, fo, lock, stat, a.key, a.win))
            if stat["cost"] > a.budget:
                print("[span] 预算 ¥%.2f 用尽,停止排新任务" % a.budget, flush=True)
                break
        for k in range(0, len(tasks), 200):
            await asyncio.gather(*tasks[k:k + 200])
            print("  已出 %d 题  花费 ¥%.2f" % (stat["n"], stat["cost"]), flush=True)
            if stat["cost"] > a.budget:
                break
    fo.close()
    print("QGEN_SPAN_DONE 题数 %d 花费 ¥%.2f(类型不符毙 %d,证据句不含靶点毙 %d)"
          % (stat["n"], stat["cost"], stat.get("killed", 0), stat.get("noev", 0)),
          flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--key", required=True)
    ap.add_argument("--corpus", default="/home/lyy2/corpus_clean.jsonl")
    ap.add_argument("--tokenizer", default="/home/lyy2/qwen3_8b")
    ap.add_argument("--exclude", action="append", default=[], help="电池 QA 池:其文档硬排除")
    ap.add_argument("--seen", action="append", default=[], help="既有 QA 池:重复问题当场丢")
    ap.add_argument("--docs_min", type=int, default=12000, help="文档字符下限(长文)")
    ap.add_argument("--docs_max", type=int, default=45000)
    ap.add_argument("--n_docs", type=int, default=400)
    ap.add_argument("--nband", type=int, default=5, help="深度分段数")
    ap.add_argument("--kper", type=int, default=2, help="每段取几个靶")
    ap.add_argument("--win", type=int, default=1600, help="送模型的节选:靶点前后各多少字符")
    ap.add_argument("--cov_min", type=float, default=0.0)
    ap.add_argument("--max_tok", type=int, default=32000, help="文档 token 上限")
    ap.add_argument("--conc", type=int, default=24)
    ap.add_argument("--budget", type=float, default=4.0, help="美元上限")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    asyncio.run(run(a))


if __name__ == "__main__":
    main()
