# -*- coding: utf-8 -*-
"""答案副本体检:锚点之后出现的同一串,到底是不是「也能回答这个问题」。

🚨**串重复不等于答案重复**(用户 2026-09-01 指出):开头说「埃菲尔铁塔在巴黎」,
后文反复出现「埃菲尔铁塔」讲它长什么样,那些重现与「它在哪」无关。所以按
`doc.count(gold)` 数出来的"副本"是上界,不是污染量。

关键词重叠判据决定不了这件事(实测:中文锚词被 df 过滤成空、`1937 UCAPAWA`
与 `eight institutions` 这类真复述被判成不可用),与 CLAUDE.md 三·五里那条
「关键词重叠找第二个答案 45 条命中全是误判」同型。

**本工具不问判官"这算不算副本",而是把后处那一段单独拿给模型,让它回答该问题** ——
答得出 gold 才算真副本(judge2 判分)。锚点那一段作对照臂:它按构造必须答得出,
对照臂通不过就说明窗口开小了或判分口径不对,数据不可信。

    python -m pte.eval.anschk --key $DS_KEY --battery /home/lyy2/qpool_held_big.jsonl \
        --out /home/lyy2/logs/anschk.jsonl
"""
from __future__ import annotations
import argparse, asyncio, json, re

import aiohttp

URL = "https://api.deepseek.com/chat/completions"
MODEL = "deepseek-chat"
PIN, POUT = 2.0 / 1e6, 8.0 / 1e6          # 人民币/token
CJK = re.compile(r"[一-鿿]")

# 🚨提示词措辞是这个工具最脆的一环:把「没有就输出 NONE」放在**指令开头、且要求
# 只输出答案本身**,会让模型对着逐字写着答案的材料照样答 NONE(实测同一条材料
# 「GPS III上增设了L1C码作为第四民用测距码」问「第四民用测距码叫什么」,旧措辞
# 答 NONE、新措辞答 L1C码)。改成先给材料与问题、把 NONE 选项放在末尾。
# 对照臂就是为抓这个而设:旧措辞下它只有 39.6%,一眼看出仪器坏了。
P_EN = ("Passage:\n{doc}\n\nQuestion: {q}\n\nAnswer using only this passage. If the passage\n"
        "states the answer, give just the answer value; if it truly does not, reply NONE.")
P_ZH = ("材料:\n{doc}\n\n问题:{q}\n\n请只根据这段材料作答。若材料中有答案就只给出答案本身;"
        "若确实没有就回答 NONE。")


def occs(doc, g):
    """带边界体检的出现位置(复用出题侧的靶串边界判据)。"""
    from pte.data.qgen_span import num_bound_ok
    out, i = [], doc.find(g)
    while i >= 0:
        if num_bound_ok(doc, i, i + len(g)):
            out.append(i)
        i = doc.find(g, i + 1)
    return out


async def ask(sess, sem, it, key, stat, fo, lock):
    seg = it["seg"]
    body = (P_ZH if len(CJK.findall(seg[:400])) > 60 else P_EN).format(doc=seg, q=it["q"])
    async with sem:
        for _ in range(3):
            try:
                async with sess.post(URL, json={"model": MODEL, "temperature": 0.0,
                                                "messages": [{"role": "user", "content": body}]},
                                     headers={"Authorization": "Bearer " + key},
                                     timeout=aiohttp.ClientTimeout(total=180)) as rp:
                    js = await rp.json()
                break
            except Exception:
                await asyncio.sleep(3)
        else:
            return
    try:
        txt = js["choices"][0]["message"]["content"].strip()
        u = js.get("usage", {})
        stat["cost"] += u.get("prompt_tokens", 0) * PIN + u.get("completion_tokens", 0) * POUT
    except Exception:
        return
    from pte.eval.judge import hit2
    hit = 0 if txt.upper().startswith("NONE") else int(hit2(it["gold"], txt)[0] > 0)
    async with lock:
        stat["n"] += 1
        stat[it["arm"]] = stat.get(it["arm"], 0) + hit
        stat[it["arm"] + "_n"] = stat.get(it["arm"] + "_n", 0) + 1
        fo.write(json.dumps({**{k: it[k] for k in ("i", "arm", "q", "gold", "pos", "dpos")},
                             "text": txt, "hit": hit}, ensure_ascii=False) + "\n")
        fo.flush()


async def run(a):
    docs = [json.loads(l)["text"] for l in open(a.corpus, encoding="utf-8")]
    rows = [json.loads(l) for l in open(a.battery, encoding="utf-8")]
    items = []
    for bi, r in enumerate(rows):
        d = docs[r["doc"]]
        g = d[r["anchor"]:r["anchor"] + r["alen"]]
        if not g.strip():
            continue
        later = [p for p in occs(d, g) if p > r["anchor"] + 200]
        if not later:
            continue
        p = max(later)                       # 离读出端最近的那份 = 最有可能被抄的
        if a.badgold:
            from pte.data.battery import badgold_reason
            if badgold_reason(r["q"], g):
                continue
        for arm, pos in (("anchor", r["anchor"]), ("later", p)):
            # 🚨later 臂的窗口下界必须卡在锚点之后:否则大窗会把锚点那句本身圈进来,
            # 量到的就不是「后处能不能答」而是「锚点能不能答」。
            lo = max(0, pos - a.win) if arm == "anchor" else max(r["anchor"] + r["alen"],
                                                                 pos - a.win)
            items.append({"i": bi, "arm": arm, "q": r["q"], "gold": g, "pos": pos,
                          "dpos": p - r["anchor"],
                          "seg": d[lo:pos + len(g) + a.win]})
    print("[anschk] 候选题 %d 条(锚点后有同串),含对照臂共 %d 次调用"
          % (len(items) // 2, len(items)), flush=True)
    fo = open(a.out, "w", encoding="utf-8")
    sem, lock = asyncio.Semaphore(a.conc), asyncio.Lock()
    stat = {"n": 0, "cost": 0.0}
    async with aiohttp.ClientSession() as sess:
        for k in range(0, len(items), 200):
            await asyncio.gather(*[ask(sess, sem, it, a.key, stat, fo, lock)
                                   for it in items[k:k + 200]])
            print("  已判 %d/%d  花费 ¥%.2f" % (stat["n"], len(items), stat["cost"]), flush=True)
            if stat["cost"] > a.budget:
                print("[anschk] 预算用尽"); break
    fo.close()
    for arm in ("anchor", "later"):
        n = stat.get(arm + "_n", 0)
        if n:
            print("  %-7s 臂: %d/%d = %.1f%%" % (arm, stat[arm], n, 100 * stat[arm] / n))
    print("🚨判读:anchor 臂按构造应当很高,偏低说明窗口 --win 太小或判分口径不对,"
          "\n      此时 later 臂的数字不可信。later 臂 = 串重现里**真能答出**的比例。")
    print("ANSCHK_DONE 花费 ¥%.2f" % stat["cost"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--key", required=True)
    ap.add_argument("--battery", default="/home/lyy2/qpool_held_big.jsonl")
    ap.add_argument("--corpus", default="/home/lyy2/corpus_clean.jsonl")
    ap.add_argument("--out", default="/home/lyy2/logs/anschk.jsonl")
    ap.add_argument("--win", type=int, default=300, help="取出现位置前后各多少字符")
    ap.add_argument("--conc", type=int, default=24)
    ap.add_argument("--badgold", action="store_true", help="剔规则判定的坏 gold")
    ap.add_argument("--budget", type=float, default=20.0, help="人民币")
    asyncio.run(run(ap.parse_args()))


if __name__ == "__main__":
    main()
