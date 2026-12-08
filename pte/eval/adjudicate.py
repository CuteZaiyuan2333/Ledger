r"""人工裁决:抽出待读条目 → 人读 → 改判表 → 最终分(2026-08-27)。

    # ① 抽:judge2 判错的全抽 + 判对的按 --fp_sample 抽样(对称裁决,防只查一头)
    python -m pte.eval.adjudicate extract --dump "<glob>" --out review.txt
    # ② 读完把改判写成 {"臂名": {"题号": 0/1}} 的 json,算最终分
    python -m pte.eval.adjudicate apply --dump "<glob>" --adj adj.json --arm r1it50

判据沿用上一轮的对称语义规则(paper_eval/adjudication.json:override_rules):
跨语言/译名与简繁变体/实体短称/蕴含(更具体或年代内)/中文数词/复合数词/列表形式/词距>1。
🚨对称 = 假阴假阳同查:只查判错的那头会系统性抬高分数。
"""
from __future__ import annotations
import argparse, glob, json, random


def load_dump(spec, world=4):
    files = sorted(glob.glob(spec))
    assert files, "找不到 dump: %s" % spec
    rows = {}
    if len(files) == 1 and ".rank" not in files[0]:
        for l in open(files[0], encoding="utf-8"):
            r = json.loads(l)
            rows[int(r["i"])] = r
        return rows
    for f in files:
        rk = int(f.rsplit(".rank", 1)[1].split(".")[0])
        for j, l in enumerate(open(f, encoding="utf-8")):
            rows[rk + j * world] = json.loads(l)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["extract", "apply"])
    ap.add_argument("--dump", required=True)
    ap.add_argument("--world", type=int, default=4)
    ap.add_argument("--out", default=None)
    ap.add_argument("--adj", default=None, help="改判 json")
    ap.add_argument("--arm", default=None, help="改判表里的臂名")
    ap.add_argument("--fp_sample", type=int, default=60, help="判对的抽多少条查假阳")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--maxchars", type=int, default=1600, help="每条输出截断")
    # 🚨问句必须一起给:gold 被错锚(问 1872 年而 gold 取了 1873 年那个数)只有对着
    # 问句才判得出来,没问句的裁决会把「模型对、gold 错」误记成模型错。
    ap.add_argument("--battery", default="/home/lyy2/qpool_heldv2_fine.jsonl")
    ap.add_argument("--corpus", default="/home/lyy2/corpus_clean.jsonl")
    ap.add_argument("--tokenizer", default="/home/lyy2/qwen3_8b")
    a = ap.parse_args()
    from pte.eval.judge import hit2
    rows = load_dump(a.dump, a.world)
    qs = {}
    if a.mode == "extract":
        from transformers import AutoTokenizer
        tk = AutoTokenizer.from_pretrained(a.tokenizer)
        docs = [json.loads(l)["text"] for l in open(a.corpus, encoding="utf-8")]
        j = 0
        for r in (json.loads(l) for l in open(a.battery, encoding="utf-8")):
            if not docs[r["doc"]][r["anchor"]:r["anchor"] + r["alen"]].strip():
                continue
            if len(tk("\n" + r["q"], add_special_tokens=False)["input_ids"]) > 64:
                continue
            qs[j] = r["q"]; j += 1
    v = {i: hit2(r["gold"], r["text"])[0] for i, r in rows.items()}
    if a.adj and a.mode == "extract":
        # 已判定的坏 gold 不再重读:它们是电池缺陷,对每个臂都一样,读了也只能再判一次坏
        bad0 = set(int(k) for k in json.load(open(a.adj, encoding="utf-8"))
                   .get("badgold", {}))
        v = {i: x for i, x in v.items() if i not in bad0}
        print("[extract] 跳过已知坏 gold %d 条" % len(bad0), flush=True)
    miss = sorted(i for i in v if v[i] == 0)
    hits = sorted(i for i in v if v[i] == 1)
    bad = sorted(i for i in v if v[i] < 0)
    if a.mode == "extract":
        rnd = random.Random(a.seed)
        samp = sorted(rnd.sample(hits, min(a.fp_sample, len(hits))))
        out = []
        out.append("judge2: 对 %d / 错 %d / 坏gold %d (n=%d)"
                   % (len(hits), len(miss), len(bad), len(rows)))
        out.append("=" * 70 + "\n【A 段】judge2 判错 —— 逐条读,找假阴性\n")
        for i in miss:
            r = rows[i]
            out.append("#%d [%s]\n  问: %s\n  gold: %s\n  答: %s\n"
                       % (i, r.get("kind", "?"), qs.get(i, "?"), r["gold"],
                          r["text"][:a.maxchars].replace("\n", " ⏎ ")))
        out.append("=" * 70 + "\n【B 段】judge2 判对的抽样 —— 找假阳性(对称裁决)\n")
        for i in samp:
            r = rows[i]
            out.append("#%d [%s]\n  问: %s\n  gold: %s\n  答: %s\n"
                       % (i, r.get("kind", "?"), qs.get(i, "?"), r["gold"],
                          r["text"][:a.maxchars].replace("\n", " ⏎ ")))
        txt = "\n".join(out)
        if a.out:
            open(a.out, "w", encoding="utf-8").write(txt)
            print("写出 %s (%d 条待读:错 %d + 抽样 %d)"
                  % (a.out, len(miss) + len(samp), len(miss), len(samp)))
        else:
            print(txt)
    else:
        adj = json.load(open(a.adj, encoding="utf-8"))
        ov = {int(k): int(x) for k, x in adj.get("overrides", {})
              .get(a.arm, {}).items()}
        badg = set(int(k) for k in adj.get("badgold", {}))
        fin = {i: ov.get(i, v[i]) for i in v if v[i] >= 0 and i not in badg}
        n, ok = len(fin), sum(fin.values())
        print("%s:judge2 %.2f%% → 裁决后 %.2f%% (n=%d,改判 %d 条,剔坏gold %d)"
              % (a.arm, 100.0 * sum(1 for i in fin if v[i] == 1) / n,
                 100.0 * ok / n, n, len(ov), len(badg)))
    print("ADJ_DONE", flush=True)


if __name__ == "__main__":
    main()
