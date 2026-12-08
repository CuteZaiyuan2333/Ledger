"""解码步的时间账(需要 GPU):CUDA graph 重放一步里核的数量、核时间之和、墙钟,以及带宽下限。

    python tests/decode_gaps.py [--ckpt ...] [--ctx 4096] [--steps 16]
下限 = (每步读取的权重字节 + 存活 K/V 字节) ÷ 实测拷贝带宽。
"""
import argparse, json, os, statistics, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import torch
from pte.model import load_checkpoint
from pte.decode import Decoder

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", default="/home/lyy2/qwen3_0.6b_native.pt")
ap.add_argument("--tokens", default="/home/lyy2/pte_bench_20260914/tokens_262144.json")
ap.add_argument("--ctx", type=int, action="append"); ap.add_argument("--steps", type=int, default=16)
ap.add_argument("--eager", action="store_true", help="逐算子路径(有算子记录,可按形状归并;图重放里只有核)")
a = ap.parse_args(); ctxs = a.ctx or [4096, 32768]
dev = "cuda"; pool = json.load(open(a.tokens))
m, cfg = load_checkpoint(a.ckpt, dev, torch.bfloat16, hidden_only=True); m.eval()
# 实测拷贝带宽(读+写各 1 GB)
x = torch.empty(1 << 29, device=dev, dtype=torch.bfloat16); y = torch.empty_like(x)
for _ in range(2): y.copy_(x)
torch.cuda.synchronize(); e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
e0.record(); [y.copy_(x) for _ in range(5)]; e1.record(); torch.cuda.synchronize()
bw = 5 * 2 * x.numel() * 2 / (e0.elapsed_time(e1) / 1e3) / 1e12
del x, y
wbytes = sum(p.numel() * 2 for p in m.parameters())
print("拷贝带宽 %.2f TB/s(读+写);权重 %.3f GB" % (bw, wbytes / 1e9))
for ctx in ctxs:
    prompt = pool[:ctx]; toks = pool[ctx:ctx + 8 + a.steps]
    dec = Decoder(m, 1, Decoder.capacity([prompt], cfg.window, 8 + a.steps), max_pos=ctx + 8 + a.steps + 8, graph=not a.eager); dec.prefill([prompt])
    for i in range(8): dec.step([toks[i]])
    torch.cuda.synchronize()
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA], record_shapes=True) as prof:
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        for i in range(a.steps): dec.step([toks[8 + i]])
        e1.record(); torch.cuda.synchronize()
    wall = e0.elapsed_time(e1) / a.steps
    evs = [e for e in prof.events() if e.device_type == torch.autograd.DeviceType.CUDA]
    n_k = len(evs) / a.steps
    ksum = sum(e.time_range.elapsed_us() for e in evs) / 1000 / a.steps
    by = {}
    for e in evs:
        by[e.name] = by.get(e.name, 0.0) + e.time_range.elapsed_us() / 1000 / a.steps
    top = sorted(by.items(), key=lambda kv: -kv[1])[:8]
    alive = len(dec.fr.alive_positions(0))
    kvb = alive * cfg.n_layers * cfg.n_kv_heads * cfg.head_dim * 2 * 2
    floor = (wbytes + kvb) / (bw * 1e12) * 1e3
    print("ctx %d: 每步 %.0f 个核, 核时间和 %.2f ms, 墙钟 %.2f ms(空隙 %.2f ms = %.0f%%);存活 %d 位 KV %.3f GB;带宽下限 %.2f ms ⟹ 达下限 %.0f%%"
          % (ctx, n_k, ksum, wall, wall - ksum, 100 * (wall - ksum) / wall, alive, kvb / 1e9, floor, 100 * floor / wall))
    for name, ms in top:
        print("    %6.3f ms  %s" % (ms, name[:90]))
    # 按 (算子, 输入形状) 归并 CPU 侧算子的设备时间,找出走慢核的线性层形状
    ops = {}
    for e in prof.key_averages(group_by_input_shape=True):
        if e.key in ("aten::mv", "aten::linear", "aten::matmul", "aten::mm", "aten::addmm") and e.device_time_total > 0:
            ops[(e.key, str(e.input_shapes)[:60])] = e.device_time_total / 1000 / a.steps
    for (k, sh), ms in sorted(ops.items(), key=lambda kv: -kv[1])[:8]:
        print("    %6.3f ms  %s %s" % (ms, k, sh))
    del dec; torch.cuda.empty_cache()
print("DECODE_GAPS_DONE")
