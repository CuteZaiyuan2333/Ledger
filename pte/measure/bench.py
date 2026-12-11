"""效率测量(单卡、BF16、批量 1):

    python -m pte.measure.bench prefill --ckpt m.pt --tokens ids.json --length 131072 [--attention full] [--repeats 5]
    python -m pte.measure.bench decode  --ckpt m.pt --tokens ids.json --length 131072 --steps 256 [--window W] [--batch B]

prefill:全序列前向并取出各层 K/V(GPU 事件计时的中位数),报告 |C(L)| 与键值字节数;
--attention full 为全注意力对照(SDPA)。
decode:Decoder.prefill 后连续 steps 步的每步耗时中位数(默认 CUDA graph 重放,--graph 0 逐算子),报告槽表容量与键值字节数;
--batch B 为并发行数(各行提示取词元池不同片段,同长),tokens/s = B/每步耗时;
--window ≥ length+steps 即全注意力对照(同一解码器,全部位置存活)。
"""
from __future__ import annotations

import argparse
import json
import statistics
import time

import torch

from .. import _accel

from ..decode import Decoder
from ..model import load_checkpoint
from ..visibility import expiry


def kv_bytes_per_pos(cfg, int8: bool = False) -> int:
    """每个存活位置的 K/V 字节:bf16 为 2·Hkv·hd·2 B 每层;int8 为 2·Hkv·hd B + 2·Hkv·4 B 尺度。"""
    per = cfg.n_kv_heads * cfg.head_dim * 2 * (1 if int8 else 2) + (cfg.n_kv_heads * 2 * 4 if int8 else 0)
    return cfg.n_layers * per


@torch.no_grad()
def bench_prefill(a):
    ov = dict(hidden_only=True)
    if a.attention:
        ov["attention"] = a.attention
    if a.window:
        ov["window"] = a.window
    m, cfg = load_checkpoint(a.ckpt, _accel.DEV, torch.bfloat16, **ov); m.eval()
    if a.compile:                                                          # 与训练/论文口径一致:整模型 torch.compile(注意力算子不透明)
        if _accel.compile_available():
            m = torch.compile(m)
        else:
            print('[warn] 当前 Python 不支持 torch.compile,改走 eager')
    ids = torch.tensor([json.load(open(a.tokens))[:a.length]], device=_accel.DEV)
    n_types = int(torch.unique(ids).numel())
    e = expiry(ids, cfg.window); alive = int((e[0] >= a.length - 1).sum())          # C(L-1) = 末位仍存活的位置数
    for _ in range(a.warmup):
        m(ids, n_types=n_types, return_kv=True)
    _accel.synchronize(); ms = []
    for _ in range(a.repeats):
        s, t = _accel.Event(enable_timing=True), _accel.Event(enable_timing=True)
        s.record(); out = m(ids, n_types=n_types, return_kv=True); t.record(); _accel.synchronize()
        ms.append(s.elapsed_time(t)); del out
    print(json.dumps(dict(mode="prefill", attention=cfg.attention, window=cfg.window, length=a.length, n_types=n_types, compile=bool(a.compile),
                          alive=alive if cfg.attention == "pte" else a.length, gpu_ms_median=statistics.median(ms), gpu_ms=ms,
                          kv_bytes=(alive if cfg.attention == "pte" else a.length) * kv_bytes_per_pos(cfg)), ensure_ascii=False))


@torch.no_grad()
def bench_decode(a):
    ov = dict(hidden_only=True)
    if a.window:
        ov["window"] = a.window
    m, cfg = load_checkpoint(a.ckpt, _accel.DEV, torch.bfloat16, **ov); m.eval()
    pool = json.load(open(a.tokens)); B = a.batch; need = a.length + a.steps * a.repeats
    assert len(pool) >= need, "词元池不够 %d 个" % need
    starts = [(b * 7919) % (len(pool) - need + 1) for b in range(B)]           # 各行取池内不同起点的片段(允许重叠)
    rows = [pool[s0:s0 + need] for s0 in starts]
    prompts = [r[:a.length] for r in rows]
    cap = Decoder.capacity(prompts, cfg.window, a.steps * a.repeats, cfg.sink)
    dec_cfg = dict((k, (v == "1") if k == "i8bf" else int(v)) for k, v in (kv.split("=") for kv in a.dec_cfg.split(",") if kv)) if a.dec_cfg else None
    dec = Decoder(m, B, cap, max_pos=need + 8, ns=a.ns or None, graph=bool(a.graph), kv_int8=bool(a.kv_int8),
                  persistent=(None if a.persistent < 0 else bool(a.persistent)), w_int8=bool(a.w_int8), dec_cfg=dec_cfg)
    t0 = time.time(); dec.prefill(prompts); _accel.synchronize(); t_pre = time.time() - t0
    meds = []
    for r in range(a.repeats):
        ms = []
        for i in range(a.steps):
            pos = a.length + r * a.steps + i
            s, t = _accel.Event(enable_timing=True), _accel.Event(enable_timing=True)
            s.record(); dec.step([rows[b][pos] for b in range(B)]); t.record(); _accel.synchronize(); ms.append(s.elapsed_time(t))
        meds.append(statistics.median(ms))
    alive = statistics.mean(len(dec.fr.alive_positions(b)) for b in range(B))
    med = statistics.median(meds)
    print(json.dumps(dict(mode="decode", window=cfg.window, length=a.length, steps=a.steps, batch=B, kv_int8=bool(a.kv_int8), fused=dec.fused,
                          persistent=dec.persistent, w_int8=dec.w_int8, prefill_s=t_pre,
                          step_ms_median=med, tokens_per_s=B / med * 1000, step_ms_per_repeat=meds, graph=bool(a.graph), cap=cap,
                          alive_end_mean=alive, kv_bytes_allocated=B * cap * kv_bytes_per_pos(cfg, bool(a.kv_int8)),
                          kv_bytes_alive=int(B * alive * kv_bytes_per_pos(cfg, bool(a.kv_int8)))), ensure_ascii=False))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="mode", required=True)
    for name in ("prefill", "decode"):
        p = sub.add_parser(name)
        p.add_argument("--ckpt", required=True); p.add_argument("--tokens", required=True); p.add_argument("--length", type=int, required=True)
        p.add_argument("--window", type=int, default=0); p.add_argument("--repeats", type=int, default=5)
        p.add_argument("--warmup", type=int, default=2, help="预热次数;torch.compile 的第二次调用会重编译,少于 2 次会把重编译算进计时")
        if name == "prefill":
            p.add_argument("--attention", default=None, choices=[None, "pte", "full"]); p.add_argument("--compile", type=int, default=0)
        else:
            p.add_argument("--steps", type=int, default=256); p.add_argument("--graph", type=int, default=1, help="0 走逐算子路径")
            p.add_argument("--batch", type=int, default=1, help="并发行数")
            p.add_argument("--kv_int8", type=int, default=0, help="1:K/V 槽表 int8")
            p.add_argument("--w_int8", type=int, default=0, help="1:int8 权重(持久核)"); p.add_argument("--persistent", type=int, default=-1, help="-1 自动/0 关/1 开")
            p.add_argument("--ns", type=int, default=0, help="Triton 批量路径 split-K 段数(0 按规则)"); p.add_argument("--dec_cfg", default="", help="如 bn=64,stages=2,i8bf=1")
    a = ap.parse_args()
    (bench_prefill if a.mode == "prefill" else bench_decode)(a)


if __name__ == "__main__":
    main()
