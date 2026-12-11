"""新旧代码速度对比(需要 GPU,旧包在 PYTHONPATH 里,如 PYTHONPATH=/home/lyy2/PTE:/home/lyy2/PSE)。
1. 注意力核 fwd / fwd+bwd(同一 nocc_x,L=32768,B=1,H16/Hkv8,hd128):旧 pse_vt vs 新 kernel(SEG 256/1024)
2. 整模型前向(0.6B,eager,L=32768):旧 EMAModel vs 新 PTEModel(另测新模型 torch.compile)
3. 解码每步耗时(0.6B,B=1,上下文 4096/32768,64 步):旧 batched_decode(eager 与 CUDA graph)vs 新 Decoder(逐算子 与 CUDA graph)
--sec 1,2,3 选节。
"""
import argparse, json, statistics, sys, time, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import torch, torch.nn.functional as F

from pte import _accel

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", default="/home/lyy2/qwen3_0.6b_native.pt")
ap.add_argument("--tokens", default="/home/lyy2/pte_bench_20260914/tokens_262144.json")
ap.add_argument("--L", type=int, default=32768)
ap.add_argument("--skip_compile", action="store_true")
ap.add_argument("--sec", default="1,2,3")
a = ap.parse_args()
dev = "cuda"; pool = json.load(open(a.tokens)); SEC = set(a.sec.split(","))


def timeit(fn, iters=10, warm=3):
    for _ in range(warm):
        fn()
    torch.cuda.synchronize(); ms = []
    for _ in range(iters):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record(); fn(); e.record(); torch.cuda.synchronize(); ms.append(s.elapsed_time(e))
    return statistics.median(ms)

# ---------- 1. 核
if "1" in SEC:
    from pte import kernel
    from pte.visibility import expiry
    from pse.kernels import pse_vt as old
    B, L, H, Hkv, hd, W = 1, a.L, 16, 8, 128, 512
    ids = torch.tensor([pool[:L]], device=dev)
    nocc_x = (expiry(ids, W) + 1).to(torch.int32)
    q = torch.randn(B, L, H, hd, device=dev, dtype=torch.bfloat16, requires_grad=True)
    k = torch.randn(B, L, Hkv, hd, device=dev, dtype=torch.bfloat16, requires_grad=True)
    v = torch.randn(B, L, Hkv, hd, device=dev, dtype=torch.bfloat16, requires_grad=True)
    do = torch.randn(B, L, H, hd, device=dev, dtype=torch.bfloat16)
    logb = torch.zeros(hd, device=dev)
    print("== 1. 注意力核  L=%d" % L)
    for name, fwd in [("旧 pse_vt(SEG256)", lambda: old.pse_attn_vt_ml(q, k, v, logb, nocc_x, hd ** -0.5, L, 64, H, 0, 1)),
                      ("新 kernel SEG256", None), ("新 kernel SEG1024", None)]:
        if fwd is None:
            seg = 256 if "256" in name else 1024
            idx = kernel.Index(nocc_x, seg=seg)
            fwd = lambda idx=idx: kernel.attention(q, k, v, hd ** -0.5, idx)
        else:
            old._DKDV_SEG = 256
        t_f = timeit(lambda: fwd())
        def fb():
            o = fwd(); o.backward(do)
            q.grad = k.grad = v.grad = None
        t_fb = timeit(fb, iters=6)
        print("  %-20s fwd %7.2f ms   fwd+bwd %7.2f ms" % (name, t_f, t_fb))
    del q, k, v, do; torch.cuda.empty_cache()

# ---------- 2. 整模型前向
if "2" in SEC:
    from pte.model import load_checkpoint
    from pse.model.model import EMAModel, EMAModelConfig
    from pse.migrate.hf2native import make_batch
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    ocfg = EMAModelConfig(**{kk: vv for kk, vv in ck["cfg"].items() if kk in EMAModelConfig.__dataclass_fields__})
    ocfg.stash_kv = False; ocfg.grad_ckpt = False; ocfg.cce = True
    om = EMAModel(ocfg); om.load_state_dict(ck["model_state_dict"], strict=False); om = om.to(dev).bfloat16().eval()
    om.register_buffer("rhos", om.rhos.float(), persistent=False); del ck
    nm, ncfg = load_checkpoint(a.ckpt, dev, torch.bfloat16, hidden_only=True); nm.eval()
    b = make_batch(ids[0].tolist(), dev); c0 = torch.zeros(1, b.unique_slots.shape[1], om.rhos.numel(), device=dev)
    n_types = int(torch.unique(ids).numel())
    print("== 2. 0.6B 整模型前向(hidden only)  L=%d" % L)
    with torch.no_grad():
        print("  %-20s %7.1f ms" % ("旧 EMAModel eager", timeit(lambda: om(b, c0), iters=5)))
        print("  %-20s %7.1f ms" % ("新 PTEModel eager", timeit(lambda: nm(ids, n_types=n_types), iters=5)))
        if not a.skip_compile and _accel.compile_available():
            cm = torch.compile(nm)
            t0 = time.time(); cm(ids, n_types=n_types); torch.cuda.synchronize(); print("  (compile %.0fs)" % (time.time() - t0))
            print("  %-20s %7.1f ms" % ("新 PTEModel compile", timeit(lambda: cm(ids, n_types=n_types), iters=5)))
            del cm
    del om, b, c0; torch.cuda.empty_cache()

# ---------- 3. 解码
if "3" in SEC:
    from pte.decode import Decoder
    from pse.tools.evalqa import load_model as old_load, prefill as old_prefill, seed as old_seed
    from pse.infer.batched_decode import BatchedPSEDecoder
    from pte.model import load_checkpoint
    om, ocfg = old_load(a.ckpt, None, dev)
    nm, ncfg = load_checkpoint(a.ckpt, dev, torch.bfloat16, hidden_only=True); nm.eval()
    print("== 3. 0.6B 解码每步(B=1,64 步中位)")
    for ctx in (4096, 32768):
        prompt = pool[:ctx]; steps = 64; toks = pool[ctx:ctx + steps]
        # 新:逐算子 与 graph
        cap = Decoder.capacity([prompt], ncfg.window, steps); new_ms = {}
        for mode in ("eager", "graph"):
            dec = Decoder(nm, 1, cap, max_pos=ctx + steps + 8, graph=(mode == "graph")); dec.prefill([prompt])
            ms = []
            for i, t in enumerate(toks):
                s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                s.record(); dec.step([t]); e.record(); torch.cuda.synchronize(); ms.append(s.elapsed_time(e))
            new_ms[mode] = statistics.median(ms[8:]); del dec
        # 旧 eager 与 graph
        tt = torch.tensor([prompt], device=dev)
        res = {}
        for mode in ("eager", "graph"):
            lg, inv, us, nk, st = old_prefill(om, tt, dev)
            od = BatchedPSEDecoder(om, 1, dev, cap=int(nk.max()) + steps + 8, Tmax=ctx + steps + 8)
            if mode == "graph":
                od.t_vec = torch.tensor([ctx], device=dev); od.capture(snapshot=False)
            old_seed(od, st, tt, inv, us, nk, dev)
            if mode == "graph":
                od._t_buf.copy_(od.t_vec)
            fn = od.step_graph if mode == "graph" else od.step
            ms = []
            for i, t in enumerate(toks):
                s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                s.record(); fn([t]); e.record(); torch.cuda.synchronize(); ms.append(s.elapsed_time(e))
            res[mode] = statistics.median(ms[8:]); del od
        torch.cuda.empty_cache()
        print("  ctx %6d:  旧 eager %6.2f ms   旧 graph %6.2f ms   新 eager %6.2f ms   新 graph %6.2f ms" % (ctx, res["eager"], res["graph"], new_ms["eager"], new_ms["graph"]))
print("BENCH_DONE")
