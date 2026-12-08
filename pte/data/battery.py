# -*- coding: utf-8 -*-
r"""按答案距离分档建电池 + 零重叠断言(2026-08-27)。

    python -m pte.data.battery --src A.jsonl --src B.jsonl \
        --exclude /home/lyy2/qpool_all16k.jsonl --minlen 8192 \
        [--out /home/lyy2/qpool_held8k.jsonl]

不给 --out 只出可用量盘点(纯读)。距离 = 锚点 token 位到文档尾的 token 数,与
rl_verdict/scan_report 同定义。**训练文档重叠必须为 0**——电池是测量仪器,
沾上训练文档就测不出泛化(2026-08-12 持出电池被污染 20.8% 的教训)。
"""
from __future__ import annotations
import argparse, json, re
from collections import defaultdict

BANDS = ((0, 2048), (2048, 4096), (4096, 8192), (8192, 16384), (16384, 1 << 40))


# ---- 坏 gold 检测器(2026-08-27,从人工裁决的 46 条反推;18 条"gold 取错对象"属语义
#      问题,规则抓不了,只覆盖四个可判别族) ----
_PCT = re.compile(r"percentage|percent\b|百分比|多少比例|占比|比率|多少个百分点")
_CALC = re.compile(r"how many (days|months|years|weeks)|how long|多少天|多少个?月|"
                   r"多少年|隔了多少|相差多少|高多少|晚多少|跨度|平均每|几个世纪|几岁")
_YEAR = re.compile(r"in (which|what) year|which year|哪一年|何年|哪年")
_DATE = re.compile(r"exact date|on what date|具体日期|哪一天|哪天|what date")
# 数值判定必须认词形数字:gold "three months"/"twenty years"/"七百餘人" 都是计数,
# 只认阿拉伯数字会把它们误判成「无数值」(回归干跑抓到的真 bug)
_HASNUM = re.compile(r"\d|\b(one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|hundred|thousand|million|billion|dozen|half)\b|[一二三四五六七八九十百千万兩两]", re.I)
_HASPCT = re.compile(r"%|百分之|分之|percent|per cent|成数")
_RANGE = re.compile(r"\d{4}\s*[-–—到至]\s*\d{4}|\d+\s*[-–—]\s*\d+|"
                    r"\d{4}年.*\d{4}年|\d+\.\d+\.\d+")
_YEARONLY = re.compile(r"^\s*\d{4}\s*(年|AD|BC|BCE|CE)?\s*$")
# 只认「结尾悬空的功能词」;此前还带了「以 the/a 开头」,把作品名 The Masses 误杀
_FRAG = re.compile(r"\b(is|are|was|were|of|from|to|in|at|by|the|a|an)\s*$", re.I)
# 回归干跑第二轮补的三族(漏抓样例:#26 问天数 gold 是起止日期、#237 问年龄 gold 是生日、
# #240 问赢几场 gold 是比分 3–1、#109 问高多少个百分点 gold 是得票率 58%)
_HOWMANY = re.compile(r"how many|多少[个只场艘部条件人次名]|几[个只场艘部条本]")
_SCORE = re.compile(r"^\s*\d+\s*[-–—]\s*\d+\s*$|^\s*\d+\.\d+\.\d+")
_DATEISH = re.compile(r"January|February|March|April|May|June|July|August|September|"
                      r"October|November|December|\d{1,2}月\d{1,2}日|\d{4}年\d{1,2}月")
_AGE = re.compile(r"how old|多大年紀|多大年纪|几岁|幾歲|at what age|多少岁|多少歲")
_DIFF = re.compile(r"高多少|差多少|多多少|少多少|by how (many|much)|相差")
_ORD = re.compile(r"^\s*(twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|"
                  r"first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth|"
                  r"eleventh|twelfth|thirteenth|fourteenth|fifteenth|sixteenth|"
                  r"seventeenth|eighteenth|nineteenth|twentieth)[- ]?"
                  r"(first|second|third|fourth|fifth|sixth|seventh|eighth|ninth)?\s*"
                  r"(episode|album|edition|event|series|volume)?\s*(overall)?\s*$", re.I)


def _norm(s):
    return re.sub(r"[\s,，。、．.·\-–—「」《》\"'()（）]", "", s).lower()


def badgold_reason(q, gold):
    """→ 判定为坏 gold 的理由字符串;好题返回 None。

    判据来自 2026-08-27 六臂全量人工裁决实际挖出的形态,四族:
      ①gold 复述问句(循环) ②问百分比而 gold 无比例 ③问计算量而 gold 是原始值
      ④问句要求的值类型 gold 给不出(问年份无年份/问确切日期只有年份/残片)
    ⚠"gold 取错对象"(问 A 而 gold 是同句里的 B)属语义,本检测器不覆盖。
    """
    g, qq = gold.strip(), q.strip()
    if not g:
        return "gold 为空"
    ng, nq = _norm(g), _norm(qq)
    if len(ng) >= 4 and ng in nq:
        return "gold 复述问句(循环)"
    if _PCT.search(qq) and not _HASPCT.search(g):
        return "问百分比而 gold 无比例"
    if _CALC.search(qq) and (_RANGE.search(g) or not _HASNUM.search(g)):
        return "问计算量而 gold 是原始值/无数值"
    if _YEAR.search(qq) and not re.search(r"\d{3,4}", g):
        return "问年份而 gold 无年份"
    if _DATE.search(qq) and _YEARONLY.match(g):
        return "问确切日期而 gold 只有年份"
    if _FRAG.search(g) and not _HASNUM.search(g):
        return "gold 是残片/无值短语"
    if _HOWMANY.search(qq) and (_SCORE.match(g) or _DATEISH.search(g)):
        return "问数量而 gold 是比分/日期"
    if _AGE.search(qq) and _DATEISH.search(g):
        return "问年龄而 gold 是日期"
    if _DIFF.search(qq) and _HASPCT.search(g):
        return "问差值而 gold 是单个比例"
    if _HOWMANY.search(qq) and _ORD.match(g):
        return "问计数而 gold 是序数"
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", action="append", required=True, help="持出 QA 池,可多次")
    ap.add_argument("--exclude", action="append", default=[],
                    help="训练用 QA 池:其文档一律剔除(零重叠)")
    ap.add_argument("--corpus", default="/home/lyy2/corpus_clean.jsonl")
    ap.add_argument("--tokenizer", default="/home/lyy2/qwen3_8b")
    ap.add_argument("--minlen", type=int, default=0, help="只保留距离 ≥ 此值的题")
    ap.add_argument("--maxp", type=int, default=16000, help="提示 token 上限,超则整题弃")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    from transformers import AutoTokenizer
    tk = AutoTokenizer.from_pretrained(a.tokenizer)
    docs = [json.loads(l)["text"] for l in open(a.corpus, encoding="utf-8")]
    ban = set()
    for p in a.exclude:
        for l in open(p, encoding="utf-8"):
            ban.add(json.loads(l)["doc"])
    print("[mkbattery] 训练文档 %d 篇(将整篇剔除)" % len(ban), flush=True)
    dlen, seen, keep = {}, set(), []
    n_dup = n_ban = n_long = n_bad = 0
    for p in a.src:
        for l in open(p, encoding="utf-8"):
            r = json.loads(l)
            key = (r["doc"], r["anchor"], r["q"])
            if key in seen:
                n_dup += 1; continue
            seen.add(key)
            if r["doc"] in ban:
                n_ban += 1; continue
            d = docs[r["doc"]]
            if not d[r["anchor"]:r["anchor"] + r["alen"]].strip():
                n_bad += 1; continue
            qid = tk("\n" + r["q"], add_special_tokens=False)["input_ids"]
            if len(qid) > 64:
                n_bad += 1; continue
            if r["doc"] not in dlen:
                dlen[r["doc"]] = len(tk(d, add_special_tokens=False)["input_ids"])
            if dlen[r["doc"]] + len(qid) + 30 > a.maxp:
                n_long += 1; continue
            ap_ = len(tk(d[:r["anchor"]], add_special_tokens=False)["input_ids"])
            r["_dist"] = dlen[r["doc"]] - ap_
            keep.append(r)
    print("[mkbattery] 弃:训练重叠 %d / 重复 %d / 超长 %d / 坏题 %d" %
          (n_ban, n_dup, n_long, n_bad), flush=True)
    bk, kd = defaultdict(int), defaultdict(int)
    for r in keep:
        for lo, hi in BANDS:
            if lo <= r["_dist"] < hi:
                bk[(lo, hi)] += 1
        kd[r.get("kind", "?")] += 1
    print("可用 %d 题 / %d 篇文档,按距离:" % (keep and len(keep) or 0,
                                             len(set(r["doc"] for r in keep))))
    for lo, hi in BANDS:
        print("  %5d-%-6s %4d" % (lo, ("%d" % hi) if hi < (1 << 30) else "∞", bk[(lo, hi)]))
    print("题型:", dict(sorted(kd.items(), key=lambda x: -x[1])))
    sel = [r for r in keep if r["_dist"] >= a.minlen]
    print("距离 ≥%d 的有 %d 题 / %d 篇文档" %
          (a.minlen, len(sel), len(set(r["doc"] for r in sel))))
    if a.out:
        assert not (set(r["doc"] for r in sel) & ban), "🚨训练文档重叠 —— 拒绝写出"
        with open(a.out, "w", encoding="utf-8") as f:
            for r in sel:
                r.pop("_dist", None)
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print("写出 %s (%d 题,与训练文档重叠 0)" % (a.out, len(sel)))
    print("MKBATTERY_DONE", flush=True)


if __name__ == "__main__":
    main()
