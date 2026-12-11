"""核参数扫描(需要 GPU):按公共入口计时,结果与默认配置对拍。

    # 前向:BM,BN,warps,stages
    python tests/sweep_attn.py --kernel fwd --L 16384 --configs "128,64,4,3;128,128,8,3;256,64,8,2"
    # 前向+反向(三核同一组块参数)
    python tests/sweep_attn.py --kernel fwd_bwd --L 8192 --configs "128,64,4,3;64,64,4,2"

每配置:编译 + 2 次预热 + 5 次计时取中位;输出与第一个配置比较(max|Δ|、cos)。
默认词表缺失时用 Zipf 随机词元,不依赖外部数据。
"""
import argparse, json, os, statistics, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import torch, torch.nn.functional as F
from pte import _accel
from pte import kernel as K
from pte.visibility import expiry

ap = argparse.ArgumentParser()
ap.add_argument("--tokens", default="")
ap.add_argument("--L", type=int, default=8192); ap.add_argument("--W", type=int, default=512)
ap.add_argument("--H", type=int, default=16); ap.add_argument("--Hkv", type=int, default=8); ap.add_argument("--hd", type=int, default=128)
ap.add_argument("--kernel", required=True, choices=["fwd", "fwd_bwd"]); ap.add_argument("--configs", required=True)
ap.add_argument("--iters", type=int, default=5)
a = ap.parse_args()
dev = _accel.DEV; L, H, Hkv, D = a.L, a.H, a.Hkv, a.hd; REP = H // Hkv; B = 1; BH = B * H

if a.tokens and os.path.exists(a.tokens):
    ids = torch.tensor([json.load(open(a.tokens))[:L]], device=dev)
else:                                                     # 无外部词表:Zipf 词元,保留 Heaps 律的规模
    gid = torch.Generator(device="cpu").manual_seed(0)
    p = 1.0 / torch.arange(1, 32001, dtype=torch.float64) ** 1.1
    ids = torch.multinomial(p, L, replacement=True, generator=gid).view(1, L).to(dev)
nocc_x = (expiry(ids, a.W) + 1).to(torch.int32).contiguous()
g = torch.Generator(device=dev).manual_seed(0)
q = torch.randn(B, L, H, D, device=dev, dtype=torch.bfloat16, generator=g)
k = torch.randn(B, L, Hkv, D, device=dev, dtype=torch.bfloat16, generator=g)
v = torch.randn(B, L, Hkv, D, device=dev, dtype=torch.bfloat16, generator=g)
do = torch.randn(B, L, H, D, device=dev, dtype=torch.bfloat16, generator=g)
scale = D ** -0.5


def timed(fn):
    fn(); fn(); _accel.synchronize()
    ms = []
    for _ in range(a.iters):
        e0, e1 = _accel.Event(enable_timing=True), _accel.Event(enable_timing=True)
        e0.record(); fn(); e1.record(); _accel.synchronize(); ms.append(e0.elapsed_time(e1))
    return statistics.median(ms)


ref = None
for cs in a.configs.split(";"):
    cfg = tuple(int(x) for x in cs.split(","))
    bm, bn, nw, ns = cfg
    K.FWD_BM, K.FWD_BN, K.FWD_WARPS, K.FWD_STAGES = bm, bn, nw, ns
    K._fwd_resolved = False
    idx = K.Index(nocc_x, cuda=False)
    try:
        qq = q.clone().requires_grad_(a.kernel == "fwd_bwd")
        t0 = time.time()
        if a.kernel == "fwd":
            def fn():
                K.attention(qq, k, v, scale, idx)
        else:
            def fn():
                o = K.attention(qq, k, v, scale, idx)
                o.backward(do, retain_graph=False)
        ms = timed(fn)
        tc = time.time() - t0 - ms * (a.iters + 2) / 1000
        with torch.no_grad():
            out = K.attention(q, k, v, scale, idx).float()
            if ref is None:
                ref = out.clone(); cmp = "(参考)"
            else:
                cmp = "max|Δ| %.3e cos %.6f" % ((out - ref).abs().max().item(),
                                               F.cosine_similarity(out.flatten(), ref.flatten(), dim=0).item())
        print("%s %-16s %8.2f ms  (编译+首跑 %.1fs)  %s" % (a.kernel, cfg, ms, max(0.0, tc), cmp), flush=True)
    except Exception as ex:                                # noqa: BLE001
        print("%s %-16s FAIL %s" % (a.kernel, cfg, str(ex).splitlines()[0][:160]), flush=True)
print("SWEEP_DONE")
