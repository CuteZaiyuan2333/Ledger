"""核参数扫描(需要 GPU):按公共入口计时,结果与默认配置对拍。

    # 前向:BM,BN,warps,stages
    python tests/sweep_attn.py --kernel fwd --L 16384 --configs "128,64,4,3;128,128,8,3;256,64,8,2"
    # 前向+反向:BM,BN,warps,stages[,DKDV_BQ[,DQ_BM[,DKDV_BM]]]
    #   前 4 项是前向块;后面可选地覆盖 dkdv 查询 tile、dq 查询块、dkdv 键块(缺省沿用模块当前值)
    python tests/sweep_attn.py --kernel fwd_bwd --L 8192 --configs "256,32,8,2,16;128,64,4,3,64"

每配置:编译 + 2 次预热 + 5 次计时取中位;输出与第一个配置比较(max|Δ|、cos)。
默认词表缺失时用 Zipf 随机词元,不依赖外部数据。CUDA 上若要只测 Triton,
先 `export PTE_NO_CUDA_KERNELS=1`(否则 128/256 键块会选到 pte/csrc 的 CUDA 核)。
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
    bm, bn, nw, ns = cfg[:4]
    bq = cfg[4] if len(cfg) > 4 else K.DKDV_BQ
    dqb = cfg[5] if len(cfg) > 5 else K.DQ_BM
    kbm = cfg[6] if len(cfg) > 6 else K.DKDV_BM
    K.FWD_BM, K.DQ_BM, K.DKDV_BM = bm, dqb, kbm
    K.FWD_BN = K.DQ_BN = bn
    K.FWD_WARPS = K.DQ_WARPS = K.DKDV_WARPS = nw
    K.FWD_STAGES = K.DQ_STAGES = K.DKDV_STAGES = ns
    K.DKDV_BQ = bq
    K._fwd_resolved = True                                # 不让 fwd_block() 按 CUDA 核再改块大小
    idx = K.Index(nocc_x, cuda=True)                      # 按上面的全局块参数建全部索引表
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
