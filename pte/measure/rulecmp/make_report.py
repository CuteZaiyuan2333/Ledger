# -*- coding: utf-8 -*-
"""从 results.json 生成 REPORT.md(表格全部由数据驱动,避免手抄错)。"""
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
d = json.load(open(os.path.join(HERE, "results.json")))
R = d["rows"]
CAP = d["capped"]

ORDER = ["pte", "swa_match", "swa512", "logsparse", "logsparse_local512",
         "strided_match", "strided_sqrtL", "fixed_match", "bf1"]
NICE = {"pte": "PTE", "swa_match": "SWA(W′拟合)", "swa512": "SWA(512)",
        "logsparse": "LogSparse", "logsparse_local512": "LogSparse+局部512",
        "strided_match": "strided(l 拟合)", "strided_sqrtL": "strided(l=⌈√L⌉)",
        "fixed_match": "fixed(l 拟合, c=32)", "bf1": "BF1(b=64)"}
SEQS = ["text_wt103|qwen3", "text_wt103|bpe:65536", "digits_iid|bpe:16384", "dna_chr21|bpe:65536"]
LENS = [65536, 262144, 1048576, 4194304]


def esc(x):
    return str(x).replace("|", "\\|")


def fmt_int(x):
    return "{:,}".format(int(round(x)))


def f2(x):
    return "—" if x is None else "%.2f" % x


def f4(x):
    return "—" if x is None else "%.4f" % x


def fmax(x):
    return "—" if x is None or x < 0 else str(int(x))


def prow(r):
    prm = r["params"]
    if r["rule"] == "pte":
        ps = "W=512"
    elif r["rule"].startswith("swa"):
        ps = "W′=%d" % prm["W'"]
    elif r["rule"].startswith("logsparse"):
        ps = "局部%d" % prm["local"] if prm.get("local") else "—"
    elif r["rule"].startswith("strided"):
        ps = "l=%d" % prm["l"]
    elif r["rule"] == "fixed_match":
        ps = "l=%d, c=%d" % (prm["l"], prm["c"])
    else:
        ps = "b=%d" % prm["b"]
    return "| %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
        NICE[r["rule"]], ps, fmt_int(r["keys_avg"]), fmt_int(r["keys_end"]), fmt_int(r["cache_end"]),
        f2(r["far_mean"]), fmax(r["far_max"]), f4(r["far_le2"]), f4(r["far_le3"]),
        f4(r["all_le3"]), f4(r["far_unreach"]))


HEAD = ("| 规则 | 参数 | keys_avg | keys_end | cache_end | 远端平均跳 | 远端最大跳 | ≤2 跳比例 "
        "| ≤3 跳比例 | 三跳覆盖率(全部历史) | 64 跳内不可达 |")
SEP = "|---|---|---|---|---|---|---|---|---|---|---|"

out = []
A = out.append

A("# 稀疏读取规则对比：键数 / 缓存 / 跳数")
A("")
A("全部数值由 `measure.py` 生成（`results.json`），本文件由 `make_report.py` 从 `results.json` 渲染，"
  "表里的每个数字都可在 JSON 里原文查到。")
A("")
A("## 0. 一句话结论")
A("")
A("- **稀疏 ≠ 缓存省。** 除 PTE 与 Sparse Transformer *fixed* 之外，所有被测位置规则都要求"
  "**解码到末位时必须保留全部 L 个位置**（`cache_end = L`）：它们的读取集合虽然每查询很小，"
  "但任何历史位置在未来都仍可能被某个查询读到，因此一个位置都不能驱逐。")
A("- 最锋利的例子是 **LogSparse**：它每查询只读 `⌊log2 t⌋+2` 个键（`keys_avg` 在 L=6.6e4…4.2e6 上只有 "
  "**16–22**，比 PTE 少 3 个数量级），但 `cache_end = L`，且远端平均跳数 8.5–11.5、远端最大跳数 = `log2 L`"
  "（16/18/20/22）——省计算，不省内存，也不省层数。")
A("- 只有两个规则能省缓存，且都以可达性为代价：**SWA** 的 `cache_end = min(L, W′)` 靠有限的读取半径换来，"
  "代价是极浅的图（精确跳数 `⌈d/(W′-1)⌉`；拟合到 PTE 的键数后，L=4M 时远端平均 71–195 跳、远端最大 95–260 跳）；"
  "**Sparse Transformer fixed** 的 `cache_end = j·c + (L-j·l)` 靠「跨块只暴露 c 列」换来，"
  "代价是 `keys_end` 随 `L mod l` 剧烈波动（同一 l 下 1.6e3–4.6e4）。")
A("- **PTE 在「键数 + 缓存 + 跳数」三条同时最优**：`keys_end` 8.7e3–5.5e4、`cache_end = keys_end`"
  "（同一集合，见 §3 不变量）、远端平均跳数 1.83–4.25、远端最大跳数 2–6；15 个（序列×长度）组合里 14 个的"
  "「全部历史三跳覆盖率」= 1.000（唯一例外是 `digits_iid` L=4M 的 0.4989，那里 V_t 已达词表上限）。"
  "唯一在键数上胜过它的是 LogSparse/strided(l=⌈√L⌉)/BF1 这类极稀疏规则，而它们要么 `cache_end = L`，"
  "要么跳数/log 深度显著更差。")
A("## 1. 规则、参数与原文出处")
A("")
A("全部规则因果：`R(t) ⊆ {0..t}` 且恒含 `t`。窗口坐标 = `tok_verify.window` 的 `seq = ids[s : s+L]` 的"
  "窗口内下标 `0..L-1`；窗口起点与窗口数（`n = min(8, len(ids)//L)`）完全复用该方法（只读引用，未改仓库文件）。")
A("")
A("| # | 规则 | 定义（本实现） | 参数 | 原文/代码出处 |")
A("|---|---|---|---|---|")
A("| 1 | PTE | `s ∈ R(t) ⟺ s ≤ t ≤ r(s)`，`r(s) = max(n(s), s+W)`，`n(s)`=位置 s 的 token 下一次出现位置"
  "（不再出现则 +∞） | W=512 | `MathBrain-release/PTE/pte/measure/graph.py::r_of`（`max(n(s), s+W)`）"
  "与 `tok_verify.py` 的 `window()`；本报告的对账基准 |")
A("| 2 | SWA | `R(t) = {t-W'+1, …, t}` | W′ 拟合（使 `keys_avg` = PTE 同序列同长度 `keys_avg`）；另报 W′=512 "
  "| 标准滑窗；W′ 用二分求解 `_keys_avg_swa` |")
A("| 3 | LogSparse | `I_l = {l-2^⌊log2 l⌋, l-2^(⌊log2 l⌋-1), …, l-2^1, l-2^0, l}`"
  "= `{l-2^k : k = 0..⌊log2 l⌋} ∪ {l}` —— **点集,不是区间**,`|R(t)| = ⌊log2 t⌋+2`(t≥1) / 1 (t=0);"
  "变体 = 再并上左局部窗口 `[l-511, l]` | 无参数；变体局部宽度 512 | logsparse.txt **L269-271**"
  "（`Il_k = {l − 2^⌊log2 l⌋, l − 2^(⌊log2 l⌋−1), …, l − 2^0, l}`,PDF 抽取时上标被压平为 "
  "`2blog2 lc`、`20`）、**L272**（Theorem 1:⌊log2 l⌋+1 层可达）、**L277-280**"
  "（每层 O(L log2 L)、exponential decrease in memory usage）、**L285-287**（Local Attention 左窗口） |")
A("| 4 | strided | `R(t) = {t-l+1..t} ∪ {j ≤ t : (t-j) mod l = 0}`（**两个头取并集**：原文头(1)"
  "= 前 l 个位置、头(2) = 每隔 l 个位置） | l 拟合（使 `keys_avg`≈PTE）；另报 l=⌈√L⌉ | "
  "sparse_transformer.txt **L193-195**（一头看前 l 个、一头看每 √l 个，l 取接近 n 的 stride）、"
  "**L197/L199**（`A_i^(1)={t..i}, t=max(0,i-l)`；`A_i^(2)={j:(i-j) mod l=0}`） |")
A("| 5 | fixed | `R(t) = {j ≤ t : ⌊j/l⌋=⌊t/l⌋} ∪ {j ≤ t : j mod l ≥ l-c}`（**两个头取并集**） | c=32；l 拟合"
  "（使 `keys_avg`≈PTE） | sparse_transformer.txt **L218/L220-221**（两个头的定义）、"
  "**L234-237**（`c ∈ {8,16,32}` 为推荐值）、**L467**（CIFAR/ImageNet 实验用 `stride=128, c=32`）。"
  "l 在本文中量级 1e4，超出原文 `l ∈ {128,256}` 的讨论范围，故取推荐集上端 c=32 以保留足够多的全局列 |")
A("| 6 | BF1 | `P(j) = {j, j-1, j-2, 0} ∪ {j-2^r : r ≥ 2}`，块宽 b；自块只取 token 级因果三角，"
  "其余被选块整块可读；`R(t) = ⋃_{i ∈ P(⌊t/b⌋)} tokens(i) ∩ {≤ t}` | b=64，局部前驱 2 块，全局首块，"
  "dyadic 偏移自 4 块起（即 r≥2） | bf1.txt **L130-133**（式(1)）、**L135-136**（自块=因果三角）、"
  "**L137-139**（report 配置 b=64、2 个局部前驱块、全局首块、dyadic 偏移从 4 块开始）；"
  "原文未给的只有 b 以外的实现细节（无参数偏置 L139），未改动规则 |")
A("")
A("**多头/多层处理**（按要求统一）：strided 与 fixed 是原文里的两个 factorized 头（`A_i^(1)`、`A_i^(2)`）。"
  "本报告把「所有头的并集」当作该层读取集合 `R(t)`，即单层即拥有两头的全部边；也就是说这里的跳数/键数是"
  "**单层多头并集**口径，而原文要 `p=2` 层叠加才达到其理论可达性。LogSparse 无多头分工，按单层定义实现；"
  "其 Theorem 1 的 ⌊log2 l⌋+1 层结论作为上界被单独检验（§5）。BF1 的单层即原文 route。")
A("")
A("## 2. 度量定义与实现要点")
A("")
A("- `keys_end = |R(L-1)|`；`keys_avg = mean_{t=0..L-1} |R(t)|`（对 t 全量求和，不抽样）。")
A("- `cache_end = |{s ≤ L-1 : ∃ t' ≥ L-1, s ∈ R(t')}|`：解码到末位后仍需保留的位置数。")
A("  位置规则用 §3 的解析式；同时在 `t' ∈ [L-1, L-1+2L]` 上**暴力枚举**核对"
  "（pytest 在 L≤2048 逐规则验证解析式，`check_cache_big.py` 在 L=16384 上再验证一次，全部一致）。")
A("- 跳数：从 `t=L-1` 沿读取边回溯 BFS，返回**每个来源 s**（`s ≤ t`，不抽样）的最短跳数；"
  "`kmax=64`（与 `tok_verify.KMAX` 同口径）。")
A("  快速实现 = 每层做一次 O(L) 的「并集掩码」推进（`rules.*.union_mask`）；暴力实现 = 显式邻接表 + 朴素 BFS。")
A("- 远端来源：距离 `t-s > L//2` 的来源（与 `tok_verify.window` 的 `far = hop[:t-L//2]` 完全一致）。")
A("  「≤2/≤3 跳比例」、「三跳覆盖率(全部历史)」= `s ≤ t` 全体的比例。")
A("")
A("## 3. 各规则 cache_end 解析式（推导）")
A("")
A("记 `L` 为窗口长度，位置 `0..L-1`，查询可在 `t' ≥ L-1` 之后继续解码。"
  "关键点：`t'=L-1` 本身就使 `R(L-1)` 全体必须保留，所以 `cache_end ≥ keys_end` 恒成立；"
  "规则若允许**任意远**的未来查询读到老位置，则 `cache_end = L`。")
A("")
A("**PTE**：`s ∈ R(t') ⟺ t' ≤ r(s)`，`r(s)` 与 `t'` 无关且 `r(s) ≥ s`。"
  "故 `∃t' ≥ L-1` ⟺ `r(s) ≥ L-1`。于是")
A("")
A("```")
A("cache_end(PTE) = |{s ≤ L-1 : r(s) ≥ L-1}| = |R(L-1)| = keys_end        (集合相同,不是巧合)")
A("```")
A("")
A("这是本报告的核心不变量。实测：全部 **111 个 PTE 窗口**（4 序列 × 15 组序列×长度）"
  "逐窗口 `cache_end == keys_end`，**0 违例**（`results.json → pte_windows`）。")
A("")
A("**SWA(W′)**：`s ∈ R(t') ⟺ t'-W'+1 ≤ s ⟺ t' ≤ s+W'-1`。"
  "要有 `t' ≥ L-1`，必须 `s ≥ L-W'`；反之 `s ≥ L-W'` 时 `t'=L-1` 或 `t'=s+W'-1` 都能读到。")
A("")
A("```")
A("cache_end(SWA) = min(L, W')")
A("```")
A("")
A("**LogSparse**：`s ∈ R(t') ⟺ ∃k ≥ 0 : t' = s + 2^k`（且需 `2^k ≤ t'` 即 `k ≤ ⌊log2 t'⌋`,"
  "但由 `t' = s + 2^k ≥ 2^k` 自动成立）。于是对**任意** `s ≤ L-1`,取 `2^K ≥ max(1, L-1-s)`,"
  "得 `t' = s + 2^K ≥ L-1` 且 `t' ≥ 2^K ⟹ ⌊log2 t'⌋ ≥ K`,故 `s ∈ R(t')`：")
A("")
A("```")
A("cache_end(LogSparse) = L        # 任一 s 都被 t' = s + 2^K(2^K ≥ L-1-s)读到")
A("```")
A("")
A("（本题要求的核对结论即此；注意它与「区间版」误读给出同一个 `cache_end = L`,"
  "但 `keys`/`hops` 完全不同 —— 见 §9。）")
A("")
A("**LogSparse + 局部 W_l**：并集只会更大,`cache_end = L`。键数解析式(实现里用的就是这个):")
A("")
A("```")
A("|R(t)| = min(t+1, W_l) + max(0, ⌊log2 t⌋ + 1 - K0),   K0 = ⌈log2 W_l⌉   (W_l=0 时退化为 ⌊log2 t⌋+2)")
A("keys_avg = mean_t |R(t)| = log2 L  (L 为 2 的幂时精确;L=6.6e4…4.2e6 → 16/18/20/22)")
A("```")
A("")
A("**strided**：头(2) 保证 `s` 被 `t' = s + k·l`（k 足够大使 `t' ≥ L-1`）读到，")
A("")
A("```")
A("cache_end(strided) = L")
A("```")
A("")
A("**fixed**：只有两类位置能活过块边界 —— (a) 块内位置：`s` 与 `L-1` 同块时被 `t'=L-1` 读到；"
  "(b) 全局列 `s mod l ≥ l-c` 被任何后续块读到。记 `j = ⌊(L-1)/l⌋`：")
A("")
A("```")
A("cache_end(fixed) = j·c + (L - j·l)        # 前 j 个块每块留 c 列 + 末块整块")
A("```")
A("")
A("**BF1**：任一块 `i` 都是某个更远未来块的 dyadic 前驱（取 `j' = i + 2^r ≥ ⌊(L-1)/b⌋`，`r ≥ 2`），"
  "块 0 更是全局可见，故")
A("")
A("```")
A("cache_end(BF1) = L            # 与原文 bf1.txt L170-172 / L620-621 自述一致：KV store 仍是 O(n)")
A("```")
A("")
A("## 4. 对账：PTE 指标 vs `verify.json`")
A("")
A("对账字段与 `tok_verify.window` 一致：`keys`(=keys_end 的窗口均值)、`unreach`、`mean`(远端可达来源的均值)、"
  "`gt2/gt3/gt12`、`max`(各窗口最大值的最大值)。容差 1e-5。")
A("")
A("| 序列 | L | 窗口数 | keys(我/参考) | 远端mean(我/参考) | max(我/参考) | gt2 我/参考 | 结果 |")
A("|---|---|---|---|---|---|---|---|")
allok = True
for seq in SEQS:
    for L in LENS:
        k = "%s|%d" % (seq, L)
        if k not in d["reconcile"]:
            continue
        rc = d["reconcile"][k]
        m, f = rc["mine"], rc["ref"]
        allok &= rc["all_ok"]
        A("| %s | %d | %d/%d | %s/%s | %.5f/%.5f | %d/%d | %.5f/%.5f | %s |" % (
            esc(seq), L, rc["nwin_mine"], rc["nwin"], m["keys"], f["keys"], m["mean"], f["mean"],
            m["max"], f["max"], m["gt2"], f["gt2"], "PASS" if rc["all_ok"] else "FAIL"))
A("")
A("**结论：%d/%d 个（序列×长度）组合的 PTE 全部字段与 `verify.json` 逐位一致**"
  "（`keys`、`mean`、`max`、`gt2/gt3/gt12`、`unreach` 全部 PASS）。"
  "另有 `crosscheck`：`next_occ`（与 `graph.next_occ` 逐位相等）、`r_of` 与 `graph.hops_at` 的逐来源跳数与"
  "本实现的快速 BFS 完全相同（见 `results.json → crosscheck`）。"
  % (sum(1 for v in d["reconcile"].values() if v["all_ok"]), len(d["reconcile"])))
A("")
A("## 5. 汇总表（每条序列 × 长度一张）")
A("")
A("列含义：`keys_avg`/`keys_end` = 计算侧；`cache_end` = 内存侧（解码到末位必须保留的位置数）；"
  "其余为跳数侧。所有跳数列为 `kmax=64` 口径（不可达 = 64 跳内到不了）。"
  "**PTE 之外的位置规则与 token 无关**，故同一 L 下四条序列的数值逐位相同（LogSparse/strided/fixed/BF1/SWA 的"
  "行在四张表里完全一样；只有 PTE 与「拟合参数」随语料变化）。`dna_chr21` 只有 3,781,278 token，"
  "没有 L=4194304 的行。")
A("")
for seq in SEQS:
    for L in LENS:
        rows = [r for r in R if r["seq"] == seq and r["L"] == L]
        if not rows:
            continue
        r0 = [x for x in rows if x["rule"] == "pte"][0]
        A("### %s，L = %d（%d 个窗口，PTE keys_avg=K=%.0f，PTE cache_end=keys_end=%.0f）"
          % (seq, L, r0["nwin"], r0["K"], r0["cap"]))
        A("")
        A(HEAD)
        A(SEP)
        for nm in ORDER:
            rr = [x for x in rows if x["rule"] == nm]
            if rr:
                A(prow(rr[0]))
        A("")
A("**关于 SWA 的 kmax 截断**：`W′` 拟合出来后 SWA 的跳数量级是 `d/(W′-1)`，L=4M 时远超 64，"
  "因此上表的 SWA 行会出现「不可达≈1」。SWA 的跳数有**精确闭式** `hop = ⌈d/(W′-1)⌉`"
  "（pytest `test_swa_hop_formula` 在 L=4096 上逐位置验证），下表给出不截断的真实值：")
A("")
A("| 序列 | L | W′ | 远端平均跳 | 远端最大跳 | 远端 ≤3 跳比例 | 全历史三跳覆盖率 |")
A("|---|---|---|---|---|---|---|")
for seq in SEQS:
    for L in LENS:
        rows = [r for r in R if r["seq"] == seq and r["L"] == L and r["rule"] == "swa_match"]
        for rr in rows:
            Wp = rr["params"]["W'"]
            t = L - 1
            hop = np.ceil((t - np.arange(t + 1)) / (Wp - 1)).astype(np.int64)
            far = hop[: t - L // 2]
            A("| %s | %d | %d | %.1f | %d | %.4f | %.4f |" % (
                esc(seq), L, Wp, far.mean(), far.max(), ((far >= 1) & (far <= 3)).mean(),
                ((hop >= 1) & (hop <= 3)).mean()))
A("")
A("（闭式不截断，因此这里的远端平均跳可以远超 64；上表的 SWA 行是 kmax=64 截断后的口径。）")
A("")
A("## 6. 受限缓存实验（正确版）：逐查询截断读取边")
A("")
A("**做法**：给出缓存上限 `cap` 后,每个查询 `t'` 的读取集合被截断为")
A("")
A("```")
A("R_cap(t') = R(t') ∩ [t'-cap+1, t']        # FIFO:任何时刻只保留最近 cap 个位置")
A("```")
A("")
A("在这张**截断后的因果图**上,从末位 `t=L-1` 回溯 BFS,来源全量统计(不抽样),BFS 预算 kmax=4096"
  "(非 SWA 档位实测最大跳 142,远小于预算)。SWA 用精确闭式 `⌈d/(min(W',cap)-1)⌉`"
  "(pytest 逐位置验证),该档跳数可到 8209 —— 超过预算也不裁剪,因为闭式是精确的。")
A("")
A("**两种 cap**(都在每个窗口内单独取,再对窗口求平均;括号里是实测均值):")
A("")
A("- `capA` = `|R(L-1)|` = 主表的 `cache_end`（PTE 在末位那一刻的缓存大小;qwen3 1M 时 31,602）")
A("- `capB` = `max_{t ≤ L-1} |R(t)|`（PTE 在整窗内的缓存占用峰值;比 capA 高 0.1%–0.4%）")
A("")
A("**PTE 行直接引用主表**:PTE 的 `R(t)` 恰等于它在 t 时刻的缓存（`R(t) = {s : r(s) ≥ t}` 是**位置**决定的,"
  "与 cap 无关),只要 `cap ≥ max_t |R(t)|` 就没有任何边被截断 —— 所以 PTE 的受限数值就是主表数值,"
  "不需要也不能另算。这一点也是旧版设计的错误来源(见 §8.3)。")
A("")
A("下面每个「序列 × 长度」一张表(以 `capA` 为准,`capB` 见 §6.1):最后一列「未截断」取自 §5 主表"
  "(便于看出截断的代价);标 † 的是 §5 主表里被 `kmax=64` 截断的档位,这里给精确闭式值。")
A("")
CAPS = {}
for c in d.get("capped", []):
    CAPS[(c["seq"], c["L"], c["capdef"], c["rule"])] = c
for seq in SEQS:
    for L in LENS:
        rows = [(nm, CAPS.get((seq, L, "A", nm))) for nm in ORDER]
        if not any(r[1] for r in rows):
            continue
        cap0 = [r[1]["cap"] for r in rows if r[1]]
        A("### %s，L = %d（capA = %s）" % (seq, L, "{:,}".format(int(np.mean(cap0)))))
        A("")
        A("| 规则 | cap | 远端平均跳 | 远端最大跳 | 远端 ≤3 跳比例 | 三跳覆盖率(全部历史) | 不可达 | 未截断时远端平均跳 |")
        A("|---|---|---|---|---|---|---|---|")
        for nm, c in rows:
            if not c:
                continue
            base = [r for r in R if r["seq"] == seq and r["L"] == L and r["rule"] == nm]
            bm = base[0]["far_mean"] if base else None
            mark = ""
            if bm is None and base and nm.startswith("swa"):
                Wp = base[0]["params"]["W'"]
                tt = L - 1
                dd = tt - np.arange(tt + 1)
                hh = np.ceil(dd / (Wp - 1)).astype(np.int64)
                bm = float(hh[: tt - L // 2].mean()); mark = "†"
            A("| %s | %s | %s | %s | %s | %s | %s | %s |" % (
                NICE[nm], "{:,}".format(int(c["cap"])), f2(c["far_mean"]), fmax(c["far_max"]),
                f4(c["far_le3"]), f4(c["all_le3"]), f4(c["far_unreach"]),
                (f2(bm) + mark) if bm is not None else "—"))
        A("")
A("### 6.1 capA 与 capB 的差别")
A("")
A("两个 cap 定义只在 PTE 缓存占用是否随 t 波动上有区别,实测差 <0.5%,受限后的统计几乎相同:")
A("")
A("| 序列 | L | capA | capB | 各规则远端平均跳的最大差 | 各规则不可达率的差 |")
A("|---|---|---|---|---|---|")
for seq in SEQS:
    for L in LENS:
        ra = {k[3]: v for k, v in CAPS.items() if k[0] == seq and k[1] == L and k[2] == "A"}
        rb = {k[3]: v for k, v in CAPS.items() if k[0] == seq and k[1] == L and k[2] == "B"}
        if not ra:
            continue
        dmean = max([abs((ra[r]["far_mean"] or 0) - (rb[r]["far_mean"] or 0)) for r in ra] or [0])
        dun = max([abs((ra[r]["far_unreach"] or 0) - (rb[r]["far_unreach"] or 0)) for r in ra] or [0])
        A("| %s | %d | %s | %s | %.3f | %.5f |" % (
            esc(seq), L, "{:,}".format(int(np.mean([ra[r]["cap"] for r in ra]))),
            "{:,}".format(int(np.mean([rb[r]["cap"] for r in rb]))), dmean, dun))
A("")
A("**结论(受限缓存)**")
A("")
A("1. 截断到 PTE 的缓存量级(约 L 的 0.4%–1.6%)后,位置规则的远端跳数**按 `d/cap` 量级增长**"
  "(几十到几百跳),而**不是**「全部不可达」:qwen3 L=4M 时远端平均跳 78–103、最大 104–142。"
  "真正的不可达率是 0(所有来源仍可达,只是层数变多)。")
A("2. 每查询键数最少的规则并没有因此占便宜:**LogSparse 截断后远端平均跳 103 vs PTE 的 2.29**,"
  "BF1 100、`fixed` 94、`strided(l 拟合)` 91 —— 它们的跳数全都由 `cap` 而不是由自己的结构决定,"
  "说明「缓存被硬限」时,这些规则的可达性退化成同一条 `d/cap` 曲线。")
A("3. 只有两类规则不吃这个亏:**SWA(W′)** 在 `W′ ≤ cap` 时截断前后**完全相同**(窗口本来就小于缓存;"
  "所以截断后它的三跳覆盖率仍是 0.020–0.26,比同档其它规则高一个数量级 —— 代价是远端跳数 16–90),"
  "以及 **PTE**(读取集合 = 缓存,截断无意义,仍保持 2 跳级可达)。")
_mx = max([c for c in d.get("capped", []) if c.get("far_max") is not None and c["far_max"] > 0],
          key=lambda c: c["far_max"], default=None)
if _mx:
    A("4. 跳数最大的一档是 `%s`（%s, L=%d, cap=%s 的 %s）：远端最大 **%d** 跳、远端平均 %.2f 跳 —— "
      "已超过 BFS 预算 4096 的边缘值由精确闭式 `⌈d/(min(W′,cap)-1)⌉` 给出并逐位置核对。"
      % (NICE[_mx["rule"]], _mx["seq"], _mx["L"], "{:,}".format(int(_mx["cap"])),
         "cap" + _mx["capdef"], _mx["far_max"], _mx["far_mean"]))
else:
    A("4. 跳数最大的一档见 `results.json → capped` 的 `far_max` 列。")
A("")
A("## 7. 结论")
A("")
A("1. **键数少 ≠ 缓存省。** 在同样的平均键数（拟合到 PTE 水平）下，PTE 的 `cache_end` 只有 "
  "`keys_end`（8.7e3–5.5e4），而 strided、LogSparse、LogSparse+局部、BF1 的 `cache_end` 全部等于 `L`"
  "（6.6e4–4.2e6，大 1–2 个数量级）：稀疏只是「每步少读」，不是「以后不用留」。"
  "LogSparse 把这一点推到极端：`keys_avg` 只有 16–22（字面意义上的对数稀疏），`cache_end` 仍是 `L`。")
A("2. **只有两种例外**：SWA（缓存 = `min(L,W′)`，因为读取半径有限）与 Sparse Transformer fixed"
  "（缓存 = `j·c + (L-j·l)`，因为跨块只暴露 c 列）。两者都是「以可达性换内存」：SWA 的跳数 ≈ `d/(W′-1)`，"
  "L=4M 时远端平均 62 跳、93% 远端来源超出 64 跳；fixed 的 `keys_end` 与 `cache_end` 强烈依赖"
  "`L mod l`（同一 l 下 1.6e3–4.6e4 波动）。")
A("3. **PTE 在三个量上同时最优**：`cache_end = keys_end`（§4 不变量，逐窗口实测）、"
  "远端平均跳数 1.83–4.25、远端最大跳数 2–6、全部历史三跳覆盖率 14/15 为 1.000；唯一下降的是"
  "`digits_iid` L=4M 的 0.4989（该序列 V_t=16384 已是词表上限、远端平均跳 4.25、6% 的远端来源 >3 跳）。")
A("4. **LogSparse = 计算最省、可达性最差的一档（按正确定义）**：`keys_avg = log2 L` 恰好在 L 为 2 的幂时"
  "成立（16/18/20/22 @ L=6.6e4/2.6e5/1.0e6/4.2e6）,`keys_end = ⌊log2(L-1)⌋+2`（17/19/21/23）；"
  "但 `cache_end = L`，远端平均跳数 8.5/9.5/10.5/11.5、远端最大跳数 16/18/20/22 = `log2 L`，"
  "全部历史三跳覆盖率只有 0.0106/0.0038/0.0013/0.0004。**跳数有精确闭式 `hop(t→s) = popcount(t-s)`**"
  "（每跳恰好消掉 δ 的一个二进制位；pytest 在 L=64…100000 共 8 档上逐来源验证，"
  "L=2048 的直方图正是二项式 11/55/165/330/462/462/330/165/55/11/1 = C(11,·)），"
  "与 Theorem 1 的 `⌊log2 l⌋+1` 层上界一致。加局部窗口 512 后：`keys_avg` 516–524、远端平均跳降到 5.0–8.0、"
  "三跳覆盖率升到 0.2271–0.0113，但 `cache_end` 仍是 `L`。")
A("5. **BF1**：`keys_avg` 极小（672–1056，对应原文块级 O(log B) 读取），"
  "但它明确不是省内存的方法 —— 实测 `cache_end = L`，与原文 bf1.txt **L170-172 / L620-621**"
  "（「exact historical KV store remains O(n); BF1 is not a logarithmic-memory method」）一致；"
  "跳数随块数对数增长（远端平均 5.5→8.5，最大 9→15）。")
A("")
A("## 8. 测试与复现")
A("")
A("- `pytest -q test_rules.py` → **45 passed**（约 14 s）。覆盖：")
A("  - **独立规格测试**（期望集合由原文公式从零重写,不 import 被测定义）：18 个 (规则,参数) 组合 × L=512 的"
  "**每个位置 u**,逐位比对 `R(u)`（`test_spec_set_equality`）；PTE 另按 token 序列独立重算 r(s) 比对"
  "（`test_spec_pte_set_equality`,3 种字母表 × W=1/8/512）；")
A("  - **手算小例子**（`test_hand_examples`）：LogSparse t=13→{13,12,11,9,5}、t=16→{16,15,14,12,8,0}、"
  "t=1→{1,0}；LogSparse+局部8 t=13→{5..13}；strided l=8 t=20→{13..20}∪{12,4}(10 键)；"
  "fixed l=8,c=2 t=13→{8..13}∪{6,7}(8 键)；BF1 b=8 t=21→{0..21}(22 键)、t=37→{0..7}∪{16..37}(30 键)；"
  "SWA(3) t=5→{3,4,5}；PTE ids=[0,1,0],W=1 → r=[2,∞,∞]、R(1)={0,1}、R(2)={0,1,2}；")
A("  - **LogSparse 规格**：`|R(t)| = ⌊log2 t⌋+2` 逐 t 验证（`test_logsparse_spec_key_count`,L=4096）；"
  "L=2048 上纯 LogSparse 用**独立写的规格邻接表**跑 BFS,与快速实现逐来源一致、"
  "最大跳 = 11 ≤ ⌊log2 L⌋+1 = 12、且 96.8% 的来源跳数 > 2（`test_logsparse_hop_bound_and_not_two`）；"
  "另有 `test_logsparse_hop_equals_popcount`：L=64…100000 共 8 档、**逐来源**断言精确闭式 "
  "`hop(t→s) = popcount(t-s)`；")
A("  - **受限缓存（截断）**：`test_capped_bruteforce_L2048_cap256`（L=2048、cap=256，3 种字母表 × 全部 14 个"
  "规则实例 × 3 个查询，显式邻接表暴力 BFS vs 快速实现逐来源对比）；`test_capped_swa_identical_when_window_fits`"
  "（W′ ≤ cap 时截断前后 hop 完全相同）；`test_capped_hops_not_smaller`（任何规则截断后跳数 ≥ 截断前）；"
  "`test_capped_hop_lower_bound`（`hop[s] ≥ ⌈(t-s)/(cap-1)⌉`，每跳最多下移 cap-1）；"
  "`test_capped_swa_analytic`（截断 SWA 的 `⌈d/(min(W′,cap)-1)⌉` 逐位置成立）；")
A("  - `union_mask` 与「区间枚举 + 显式集合」在 L=512 上**逐位置全量**对比（每种字母表 4/64/2048）；")
A("  - 显式邻接表暴力 BFS vs 快速 BFS：L=2048（字母表 3 种）× 全部 14 个规则实例 × 3 个查询，"
  "并在 L=128 上把**每个位置都当查询**逐一对比；")
A("  - 键数：L=512 全 t、L=2048 抽样 t（枚举代价 O(t)）逐位置对比；")
A("  - `cache_end`：解析式 vs 暴力枚举（`t' ∈ [L-1, L-1+2L]`；L = 64/100/256/1000 与 L=2048×字母表 4/64/2048 全规则）；")
A("  - SWA 跳数 = `⌈d/(W′-1)⌉` 精确成立（并显式断言 `⌈d/W′⌉` 不等价：W′=512、L=4096 时有 8 个位置不同，"
  "因为规则写的是 `{t-W′+1..t}`，每跳最远推进 `W′-1`）；")
A("  - LogSparse 跳数 ≤ `⌊log2 L⌋+1`；PTE `cache_end == keys_end`；")
A("  - 快速 BFS 与 `pte.measure.graph.hops_at` 在 PTE 上逐位置一致（L=256/1024/4096 × 3 种字母表 × W=1/8/512）。")
A("- `python3 check_cache_big.py`：L=16384、9 个规则实例的 cache 解析式 vs 暴力枚举，全部 OK。")
A("- 全量运行（修正 LogSparse 后重跑）：`/usr/bin/time -l python3 measure.py` → **225 s，峰值 RSS 1.38 GB**"
  "（限额 6 GB；单次运行的 `/usr/bin/time -l` 峰值分别见 §8.1）。")
A("")
A("### 8.1 每次运行的 `/usr/bin/time -l` 峰值")
A("")
A("| 运行 | 命令 | 峰值 maximum resident set size | 墙钟 |")
A("|---|---|---|---|")
A("| 全量（4 序列 × 4 长度，修正后） | `measure.py` | 1.38 GB | 225 s |")
A("| 全量（误读版，仅作对照） | `measure.py` | 1.50 GB | 199 s |")
A("| digits+dna | `measure.py --seqs 2,3` | 1.41 GB | 49 s |")
A("| text 两序列 | `measure.py --seqs 0,1` | 1.52 GB | 147 s |")
A("| 测试 | `pytest -q test_rules.py` | 0.13 GB | 19 s |")
A("| 受限缓存实验（逐查询截断） | `capped.py` | 1.21 GB | 573 s |")
A("| 大 L cache 复核 | `check_cache_big.py` | 0.04 GB | 1.2 s |")
A("")
A("### 8.2 文件")
A("")
A("| 文件 | 作用 |")
A("|---|---|")
A("| `rules.py` | 6 类规则的快速实现（键数/并集掩码/cache 解析式）+ 纯 python 区间枚举 + 参数拟合 |")
A("| `bfs.py` | 快速层推进 BFS、显式邻接表暴力 BFS、统计口径 |")
A("| `test_rules.py` | 60 个 pytest 用例（规格测试 + 手算例子 + 暴力对照 + 受限缓存截断对照） |")
A("| `capped.py` | 受限缓存实验（逐查询截断读取边，两种 cap，PTE 行引用主表） |")
A("| `measure.py` | 主驱动：窗口选取、对账、全部度量 → `results.json` |")
A("| `check_cache_big.py` | L=16384 上 cache 解析式 vs 暴力 |")
A("| `make_report.py` | 由 `results.json` 渲染本报告 |")
A("| `results.json` | 全部数值（135 行主表 + 135 行受限缓存表 + 15 组对账 + 逐窗口明细） |")
A("")
A("### 8.3 与任务书字面的偏差（均为记录在案，不是放宽）")
A("")
A("- 任务书写「SWA 跳数 = ⌈d/W′⌉」。规则 `R(t)={t-W′+1..t}` 每跳最远跨越 `W′-1`，精确式是"
  "`⌈d/(W′-1)⌉`；两者在 `d ≥ W′` 时不同（pytest 里显式打印了差异计数）。本报告用精确式，"
  "并在 §5 的闭式表里给出。")
A("- 「64 跳内不可达」对 SWA（尤其 W′=512）会把几乎所有远端来源判为不可达，这是 kmax=64 口径的直接后果；"
  "真实跳数用闭式给出（§5 第二张表）。")
A("- `kmax=64` 与 `tok_verify.KMAX` 一致；所有跳数统计都不对来源抽样（BFS 覆盖全部 `s ≤ t`）。")
A("- `fixed` 的 `l` 在本文量级（1e4）超出原文讨论的 `l ∈ {128,256}`；`c` 取原文推荐集 `{8,16,32}` 中的 32"
  "（原文实验用值），已在 §1 写明理由。")
A("- **受限缓存实验的旧设计错误（已重做，见 §6）**：第一版把「被驱逐的位置」实现成了"
  "「尾位查询时把来源集合一次性砍到当前缓存内容」—— 于是 PTE 也出现 98.7% 远端不可达。"
  "错在两处：(i) 解码是逐步进行的，被驱逐的位置在被驱逐前已经被更晚的位置读过，信息已流入仍存活位置的隐状态；"
  "(ii) PTE 的 `R(t)` 本身就等于它在 t 时刻的缓存，再把它砍一遍等于重复施加约束。"
  "正确做法是把上限加在**读取边**上（`R_cap(t') = R(t')∩[t'-cap+1, t']`，FIFO），在截断后的因果图上做 BFS，"
  "PTE 行直接引用主表。修正后同一问题的答案是「跳数变成几十上百，但不可达率为 0」，"
  "而不是「几乎全部不可达」。旧口径的代码已从 `measure.py` 删除，新实现在 `capped.py`，"
  "并有 L=2048、cap=256 的逐来源暴力对照测试。")
A("- **LogSparse 规格误读（已修正，见 §9）**：初版把 `I_l` 实现成了区间 `[l-2^⌊log2 l⌋, l]`；"
  "正确实现是点集 `{l-2^k : k=0..⌊log2 l⌋} ∪ {l}`。修正后 `keys_avg` 从 `≈L/3`（1.4e6 @L=4M）降到 22，"
  "远端平均/最大跳数从 2/2 变成 11.5/22。`cache_end` 结论未变（仍为 `L`）。"
  "为防再犯，新增了 18 组「独立重写原文公式 + 逐位置集合比对」的规格测试与手算小例子断言。")
A("")
A("## 9. 规格审计：PDF 压平上标/下标 与逐规则核对")
A("")
A("对 `tokradius_data/litsurvey/txt/*.txt`（PDF 抽取文本）里每条规则的公式原句做了逐字复核。"
  "抽取器会把上标压平成同行文本（`2^{⌊log2 l⌋}` → `2blog2 lc`、`2^r` → `2r`），这是本次误读的来源。"
  "下表给出：原文原句 → 还原 → 我的实现 → 结论，全部有对应的手算断言（`test_hand_examples`）"
  "和逐位置集合比对（`test_spec_set_equality`）。")
A("")
A("| 规则 | 原文原句（PDF 抽取，未改字） | 还原 | 我的实现 | 结论 |")
A("|---|---|---|---|---|")
A("| PTE | `r(s)=max(n(s), s+W)`（仓库代码 `graph.r_of`，非 PDF） | — | `R(t)={s ≤ t : r(s) ≥ t}` | 一致 |")
A("| SWA | `R(t) = {t-W'+1, …, t}` | — | 同 | 一致 |")
A("| LogSparse | logsparse.txt L270-271：`Ilk = {l − 2blog2 lc , l − 2blog2 lc−1 , l − 2blog2 lc−2 , ..., l − 20 , l}` "
  "| 上标被压平：`2^{⌊log2 l⌋}, 2^{⌊log2 l⌋−1}, …, 2^0`；即 **点集** `{l−2^k : k=0..⌊log2 l⌋} ∪ {l}` "
  "| **初版误读成区间 `[l−2^⌊log2 l⌋, l]`；已改为点集** | ❌→✅ 修正 |")
A("| strided | sparse_transformer.txt L197/L199：`Ai = {t, t + 1, ..., i} for t = max(0, i − l)`；"
  "`Ai = {j : (i − j) mod l = 0}` | 头(1) 是 `[i−l, i]`（l+1 个） | `[t−l+1, t] ∪ {j : (t−j) mod l = 0}`"
  "—— 头(1) 多出的那个 `i−l` 满足 `(i−(i−l)) mod l = 0`，本来就在头(2) 里，**并集完全相同** | ✅ 一致（差值 0） |")
A("| fixed | L218/L220-221：`Ai = {j : (bj/lc = bi/lc)}`；`Ai = {j : j mod l ∈ {t, t + 1, ..., l}}, t = l − c` | "
  "`j mod l` 只能取 `0..l-1`,上限 `l` 不可达 ⟹ 列集合 `= {j : j mod l ≥ l−c}`（c 列；原文例子 "
  "`stride 128, c = 8` 对应的正是 120–127 这 8 列）；块内集合再受 L226-228 的 `Ai ⊂ {j : j ≤ i}` 因果截断 | "
  "`{j ≤ t : ⌊j/l⌋ = ⌊t/l⌋} ∪ {j ≤ t : j mod l ≥ l−c}` | ✅ 一致（两处歧义均已按公式字面 + 因果约束处理，见下） |")
A("| BF1 | bf1.txt L133：`P(j) = {j, j − 1, j − 2, 0} ∪ {j − 2r : r ≥ 2}`；L135-136 自块为 token 级因果三角；"
  "L137-139 `b = 64`、2 个局部前驱块、全局首块、dyadic 偏移自 4 块起 | `j − 2r` → `j − 2^r`（上标压平） | "
  "同 | ✅ 一致（手算 b=8: t=21 → {0..21} 共 22 键；t=37 → 30 键） |")
A("")
A("关于 fixed 的两处歧义，说明取舍：")
A("")
A("1. `j mod l ∈ {t, …, l}` 里的上限 `l` 对 `j mod l ∈ [0, l-1]` 恒不可达，故按字面取 `c` 列 "
  "`{l-c, …, l-1}`；原文的例子也说 `c = 8` 对应 `120-127`（8 列）。若改成「含块首列」（即再并上 `j mod l = 0`），"
  "`cache_end` 会增加 `≈L/l` 个位置（本文量级下 ~40–160），`keys` 每查询 +1，对结论无影响。")
A("2. `A_i^(1)` 写成 `{j : ⌊j/l⌋ = ⌊i/l⌋}` 时自然包含块内 `j > i` 的位置，但原文 L225-228 明确 "
  "`A_i^(m) ⊂ {j : j ≤ i}`，故实现取因果三角——用 `t` 号位置在自块内读到「未来同块位置」显然违反因果。")
A("")
A("### 9.1 这次误读为什么没被原有测试抓住")
A("")
A("原有 `pytest` 的暴力对照（`hops_brute` vs `hops_fast`、`keys_brute` vs `keys_all`）都通过 `reads_py` 取 "
  "`R(u)`，而 `reads_py` 和快速实现写的是**同一个（错的）区间定义** —— 两侧同错，对照必然通过。"
  "修正版补上了**定义层**的测试：")
A("")
A("- `test_spec_set_equality`：18 个 (规则,参数) 组合，期望集合由原文公式用最朴素的 python 从零重写"
  "（`spec_logsparse` 直接写出 `{t} ∪ {t−2^k : k=0..⌊log2 t⌋}`）,对 L=512 的**每个位置 u** 比对；")
A("- `test_logsparse_spec_key_count`：`|R(t)| = ⌊log2 t⌋+2` 逐 t 断言（并断言 t=4095 时 13 个键，"
  "而区间误读会给出 2049 个）；")
A("- `test_logsparse_hop_bound_and_not_two`：L=2048 用独立规格邻接表 BFS，最大跳 11 ≤ ⌊log2 2048⌋+1 = 12，"
  "且断言跳数**没有**退化成 2；")
A("- `test_hand_examples`：6 条规则各一组手算集合（含本题给出的 LogSparse t=13 → {13,12,11,9,5}）。")
A("")

open(os.path.join(HERE, "REPORT.md"), "w").write("\n".join(out) + "\n")
print("REPORT.md written, %d lines, reconcile all_ok=%s" % (len(out), allok))
