# -*- coding: utf-8 -*-
"""通用任务池 teacher 采样:messages → chat 模板 → vLLM 贪心,产出 DumpPipe 直读格式。

max_tokens 按大类分档(代码/总结/写作类长,问答类短)。只存 ids(SFT 用)。
用法(双卡分片):
    PYTHONPATH=/home/lyy2/PTE CUDA_VISIBLE_DEVICES=2 \
    /home/lyy2/miniconda3/envs/vllm/bin/python -m pte.data.teacher_sample \
        --pool /home/lyy2/general_tasks.jsonl --shard 0/2 --out /home/lyy2/tdump_gen_0
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

LONG_CATS = ("代码", "总结", "写作", "翻译", "问题分析", "逻辑")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/home/lyy2/qwen3_0.6b")
    ap.add_argument("--pool", required=True)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--maxp", type=int, default=12000)
    ap.add_argument("--gen_long", type=int, default=640)
    ap.add_argument("--gen_short", type=int, default=256)
    ap.add_argument("--gpu_util", type=float, default=0.6)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--skip", type=int, default=0,
                   help="跳过本分片前 N 条 —— 用于把一个慢分片的剩余部分拆到别的卡上")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--rep_penalty", type=float, default=1.0,
                   help="重复惩罚。1.0=关(既有行为)。长答任务建议 1.05-1.1 —— "
                        "贪心在长生成上必掉循环,这是唯一有效的修法,加 max_tokens 无用。")
    ap.add_argument("--chunk", type=int, default=64,
                   help="每生成多少条落一次盘。产物随时可读、断了能续跑(同 --out 直接重启即可)。"
                        "块太小会让 vLLM 频繁排空重灌,64 起步。")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    from transformers import AutoTokenizer
    tk = AutoTokenizer.from_pretrained(a.model)
    eos = tk.eos_token_id
    pad = tk.pad_token_id if tk.pad_token_id is not None else eos
    si, sk = (int(x) for x in a.shard.split("/"))
    rows = []
    for j, l in enumerate(open(a.pool, encoding="utf-8")):
        if j % sk != si:
            continue
        rows.append(json.loads(l))
        if a.limit and len(rows) >= a.skip + a.limit:
            break
    rows = rows[a.skip:]
    prompts, plens, longs, kept = [], [], [], []
    drop = 0
    # 批量编码:HF fast tokenizer 的批接口走 Rust 多线程,输出与逐条编码**逐位相同**
    # (实测 240/240),而逐条编码是单线程 —— xl2 每分片 3.99 亿 token,逐条要 8.5 分钟。
    # ⚠曾试过「按文档缓存前缀编码」(同篇文档被 ~24 个问题各编一次,19 倍白编),
    #   但实测只有 42/240 逐位相同 —— **BPE 会跨切点合并**,拼接结果与整串编码不同,
    #   那是静默分叉(教师看到的 token 与不缓存时不一样),已废弃。批量编码没有这个问题。
    _txts, _rows = [], []
    for r in rows:
        try:
            _txts.append(tk.apply_chat_template(
                [{"role": m["role"], "content": m["content"]} for m in r["messages"]],
                tokenize=False, add_generation_prompt=True, enable_thinking=False))
            _rows.append(r)
        except Exception:
            drop += 1
    _ids = []
    for i in range(0, len(_txts), 64):
        _ids += tk(_txts[i:i + 64], add_special_tokens=False)["input_ids"]
    del _txts
    for r, ids in zip(_rows, _ids):
        if len(ids) > a.maxp:
            drop += 1
            continue
        prompts.append(ids)
        plens.append(len(ids))
        longs.append(any(c in r["cat"] for c in LONG_CATS))
        kept.append(r)
    print("[池] 分片%s  %d 条(弃 %d)  长答类 %.0f%%"
          % (a.shard, len(prompts), drop, 100 * sum(longs) / max(1, len(longs))),
          flush=True)

    from vllm import LLM, SamplingParams, TokensPrompt
    llm = LLM(model=a.model, dtype="bfloat16", gpu_memory_utilization=a.gpu_util,
              enable_prefix_caching=True, max_model_len=a.maxp + a.gen_long + 8)
    import time
    t0 = time.time()
    Lmax = a.maxp + a.gen_long + 8

    # 分块生成 + 逐块落盘。整片跑完才写盘的老做法有两个硬伤:
    # 进度不可见(目录空着,看着像死了),中途一断整片全丢、只能重跑。
    # 代价是块与块之间 vLLM 要排空重灌一次,块开大些(默认 64)就可忽略。
    mp = os.path.join(a.out, "ids.npy")
    done = {}
    mf = os.path.join(a.out, "meta.jsonl")
    if os.path.exists(mp) and os.path.exists(mf):          # 续跑:已完成的跳过
        for l in open(mf, encoding="utf-8"):
            try:
                r = json.loads(l)
                done[r["i"]] = r
            except Exception:
                pass
        ids_mm = np.lib.format.open_memmap(mp, mode="r+")
        if ids_mm.shape != (len(prompts), Lmax):
            raise SystemExit("[续跑] ids.npy 形状 %s 与本次 (%d,%d) 不符,请换 --out 或删旧产物"
                             % (ids_mm.shape, len(prompts), Lmax))
        print("[续跑] 已有 %d 条,跳过" % len(done), flush=True)
    else:
        ids_mm = np.lib.format.open_memmap(mp, mode="w+", dtype=np.int32,
                                           shape=(len(prompts), Lmax))
        ids_mm[:] = pad
    # index.json 先写,目录从第一刻起就是自描述的;complete 收官时置真
    def _wr_index(complete):
        json.dump(dict(model=a.model, fingerprint="general_teacher", d=1024, L=Lmax,
                       N=len(prompts), K=a.gen_long, src="general", qdtype="none",
                       gen=a.gen_long, dscale=None, complete=complete,
                       note="通用任务teacher贪心采样,只存ids"),
                  open(os.path.join(a.out, "index.json"), "w"), ensure_ascii=False, indent=1)
    _wr_index(False)

    fmeta = open(mf, "a", encoding="utf-8")
    ncap = len([1 for r in done.values() if r.get("cap")])
    ndone = len(done)
    for flag, mt in ((True, a.gen_long), (False, a.gen_short)):
        idx = [i for i in range(len(prompts)) if longs[i] == flag and i not in done]
        if not idx:
            continue
        # 贪心(temperature=0)在长生成上会掉重复循环:第一期 1747 条未终止样本里 81% 是复读
        # (`the GFDL` 连写 1583 遍这种)。加 max_tokens 治不了,只会让同一个循环转更久。
        # repetition_penalty 是标准解;默认 1.0 保持既有行为不变,要用时显式传。
        sp = SamplingParams(temperature=a.temperature, max_tokens=mt,
                            repetition_penalty=a.rep_penalty)
        for s0 in range(0, len(idx), a.chunk):
            blk = idx[s0:s0 + a.chunk]
            res = llm.generate([TokensPrompt(prompt_token_ids=prompts[i]) for i in blk],
                               sp, use_tqdm=False)
            for i, o in zip(blk, res):
                g = [int(v) for v in o.outputs[0].token_ids]
                # 保留末尾 EOS:终止符是监督目标,剥掉它模型永远学不到"停"
                cap = len(g) >= mt          # 顶格未终止:仍保留(长答类截尾属常态)
                ncap += cap
                full = prompts[i] + g
                ids_mm[i, :len(full)] = np.asarray(full, dtype=np.int32)
                ids_mm[i, len(full):] = pad
                fmeta.write(json.dumps(dict(i=i, plen=len(prompts[i]), n=len(full),
                                            npos=max(1, len(g)), fam="gen",
                                            cat=kept[i]["cat"], t_ce=None, cap=bool(cap)),
                                       ensure_ascii=False) + "\n")
            ids_mm.flush()
            fmeta.flush()
            os.fsync(fmeta.fileno())
            ndone += len(blk)
            print("[落盘] %d/%d 条  顶格 %d  %.0fs" % (ndone, len(prompts), ncap,
                                                   time.time() - t0), flush=True)
    fmeta.close()
    ids_mm.flush()
    _wr_index(True)
    print("[存盘] %s  %d 条  顶格 %d  %.0fs" % (a.out, len(prompts), ncap,
                                            time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
