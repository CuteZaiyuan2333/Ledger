# -*- coding: utf-8 -*-
"""教师采样舰队:发射/状态/验收/停止,一个入口,配方定死。

    python -m pte.data.sample_fleet launch --name full --pools /home/lyy2/pools/full_s0.jsonl,... \
        --gpus 0,2,6,7 --maxp 33000 [--gen 1024]
    python -m pte.data.sample_fleet status --name full
    python -m pte.data.sample_fleet verify --name full     # 终止率/循环抽检/命中 gold
    python -m pte.data.sample_fleet stop

配方(改前先问,见 tools/README):util 0.95 定值、rep_penalty 1.05、chunk 128 逐块落盘、
--shard 0/1(池已按文档分好片)。产物 /home/lyy2/dumps/<name>_<i>/,日志 /home/lyy2/logs/。
防呆:launch 拒绝重复发射(今天 09:59 重复发射把日志截断);stop 连 VLLM::EngineCore 一起杀。
"""
from __future__ import annotations
import argparse, glob, json, os, random, subprocess, sys, time

LOGD = "/home/lyy2/logs"
DUMPD = "/home/lyy2/dumps"
PY_VLLM = "/home/lyy2/miniconda3/envs/vllm/bin/python"


def _alive() -> list[str]:
    out = subprocess.run(["pgrep", "-af", "general_sample|VLLM::EngineCore"],
                         capture_output=True, text=True).stdout.strip()
    return [l for l in out.splitlines() if "pgrep" not in l and "sample_fleet" not in l]


def cmd_launch(a):
    live = _alive()
    if live and not a.force:
        raise SystemExit("[launch] 🚨已有采样/引擎进程在跑(%d 个),拒绝重复发射。"
                         "确要并行先 stop 或 --force:\n  %s" % (len(live), live[0][:120]))
    os.makedirs(LOGD, exist_ok=True)
    pools = a.pools.split(",")
    gpus = a.gpus.split(",")
    assert len(pools) == len(gpus), "池数 %d != 卡数 %d" % (len(pools), len(gpus))
    for i, (p, g) in enumerate(zip(pools, gpus)):
        out = "%s/%s_%d" % (DUMPD, a.name, i)
        log = "%s/samp_%s_%d.log" % (LOGD, a.name, i)
        cmd = ("PATH=/home/lyy2/miniconda3/envs/vllm/bin:/home/lyy2/.local/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin:/usr/games "   # setsid 非交互 shell 无 conda PATH,vLLM 编译要 ninja
               "PYTHONUNBUFFERED=1 PYTHONPATH=/home/lyy2/PTE CUDA_VISIBLE_DEVICES=%s "
               "%s -u -m pte.data.teacher_sample --model %s --pool %s --shard 0/1 "
               "--maxp %d --gen_short %d --gen_long %d --rep_penalty %s "
               "--chunk 128 --gpu_util 0.95 --out %s"
               % (g, PY_VLLM, a.model, p, a.maxp, a.gen, a.gen, a.rep, out))
        subprocess.run("setsid nohup bash -c %s > %s 2>&1 < /dev/null &"
                       % (json.dumps(cmd), log), shell=True, cwd="/home/lyy2/PSE")
        print("  片%d gpu%s ← %s" % (i, g, p))
    print("[launch] %d 片已发射;status/verify 查看" % len(pools))


def cmd_status(a):
    for log in sorted(glob.glob("%s/samp_%s_*.log" % (LOGD, a.name))):
        last = ""
        for l in open(log, encoding="utf-8", errors="ignore"):
            if "[落盘]" in l or "### " in l or "Error" in l:
                last = l.strip()
        print("  %-36s %s" % (os.path.basename(log), last[:110]))
    print("  存活进程 %d" % len(_alive()))


def cmd_verify(a):
    sys.path.insert(0, "/home/lyy2/PSE")
    import numpy as np
    from transformers import AutoTokenizer
    tk = AutoTokenizer.from_pretrained(a.model)
    EOS = {tk.eos_token_id, tk.convert_tokens_to_ids("<|im_end|>")}

    def loops(t, w=48):
        if len(t) < w * 4:
            return 0
        tail = tuple(t[-w:])
        return sum(1 for s in range(0, len(t) - w) if tuple(t[s:s + w]) == tail)

    tot = fin = hit = nh = 0
    samp = []
    for d in sorted(glob.glob("%s/%s_[0-9]" % (DUMPD, a.name))):
        pool_path = None                      # 命中 gold 需要池;按片号找
        i = int(d.rsplit("_", 1)[1])
        meta = [json.loads(l) for l in open(d + "/meta.jsonl", encoding="utf-8")]
        ids = np.load(d + "/ids.npy", mmap_mode="r")
        pool = None
        if a.pools:
            pool = [json.loads(l) for l in open(a.pools.split(",")[i], encoding="utf-8")]
        for r in meta:
            tot += 1
            g = r["n"] - r["plen"]
            fin += (0 < g < a.gen and int(ids[r["i"], r["n"] - 1]) in EOS)
            if pool and pool[r["i"]].get("gold"):
                nh += 1
                hit += pool[r["i"]]["gold"] in tk.decode(
                    np.asarray(ids[r["i"], r["plen"]:r["n"]]).tolist())
            if len(samp) < 4000 and random.random() < 0.05:
                samp.append((d, r))
    print("[verify] %d 条:自主终止 %.2f%%" % (tot, 100.0 * fin / max(1, tot)))
    if nh:
        print("         教师严判命中 gold %.1f%%(宽判上限另算,伪错约 4-8pp)" % (100.0 * hit / nh))
    random.seed(5)
    nl = 0
    CC = {}
    for d, r in random.sample(samp, min(300, len(samp))):
        if d not in CC:
            CC[d] = np.load(d + "/ids.npy", mmap_mode="r")
        t = [int(v) for v in CC[d][r["i"], r["plen"]:r["n"]]]
        nl += (loops(t) >= 2)
    print("         循环抽检 %d/300(rep_penalty 正常应≈0)" % nl)


def cmd_stop(a):
    subprocess.run(["pkill", "-f", "[g]eneral_sample"])
    subprocess.run(["pkill", "-f", "[V]LLM::EngineCore"])
    time.sleep(8)
    left = _alive()
    print("[stop] 残留 %d" % len(left))
    for l in left[:4]:
        print("   ", l[:120])


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("launch")
    s.add_argument("--name", required=True)
    s.add_argument("--pools", required=True)
    s.add_argument("--gpus", required=True)
    s.add_argument("--model", default="/home/lyy2/qwen3_8b")
    s.add_argument("--maxp", type=int, required=True,
                   help="必须 > 最长文档+模板+问句 = 零截断;先量再填")
    s.add_argument("--gen", type=int, default=1024)
    s.add_argument("--rep", default="1.05")
    s.add_argument("--force", action="store_true")
    for nm in ("status", "verify"):
        s = sub.add_parser(nm)
        s.add_argument("--name", required=True)
        s.add_argument("--model", default="/home/lyy2/qwen3_8b")
        s.add_argument("--pools", default="", help="verify:给池才能算 gold 命中")
        s.add_argument("--gen", type=int, default=1024)
    sub.add_parser("stop")
    a = ap.parse_args()
    {"launch": cmd_launch, "status": cmd_status, "verify": cmd_verify, "stop": cmd_stop}[a.cmd](a)


if __name__ == "__main__":
    main()
