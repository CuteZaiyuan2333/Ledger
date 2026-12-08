"""核参数扫描(需要 GPU):对 _fwd/_dq/_dkdv 逐配置计时并与默认配置对拍。

    python tests/sweep_attn.py --kernel fwd --L 32768 --configs "64,64,4,1;128,64,8,1;128,128,8,2"
        fwd/dq 配置 = BM(查询块),BN(键块),num_warps,num_stages
    python tests/sweep_attn.py --kernel dkdv --L 32768 --configs "64,64,4,2,1024;128,64,8,2,1024"
        dkdv 配置 = BLK(键块),BQ(查询块),num_warps,num_stages,SEG(排序段)
每配置:编译 + 2 次预热 + 5 次计时取中位;输出与第一个配置逐元素比较(max|Δ|、cos)。
"""
import argparse, json, os, statistics, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import torch, torch.nn.functional as F
from pte import kernel as K
from pte.visibility import expiry

ap = argparse.ArgumentParser()
ap.add_argument("--tokens", default="/home/lyy2/pte_bench_20260914/tokens_262144.json")
ap.add_argument("--L", type=int, default=32768); ap.add_argument("--W", type=int, default=512)
ap.add_argument("--H", type=int, default=16); ap.add_argument("--Hkv", type=int, default=8); ap.add_argument("--hd", type=int, default=128)
ap.add_argument("--kernel", required=True, choices=["fwd", "dq", "dkdv"]); ap.add_argument("--configs", required=True)
ap.add_argument("--iters", type=int, default=5)
a = ap.parse_args()
dev = "cuda"; L, H, Hkv, D = a.L, a.H, a.Hkv, a.hd; REP = H // Hkv; B = 1; BH = B * H
ids = torch.tensor([json.load(open(a.tokens))[:L]], device=dev)
nocc_x = (expiry(ids, a.W) + 1).to(torch.int32).contiguous()
g = torch.Generator(device=dev).manual_seed(0)
q = torch.randn(B, L, H, D, device=dev, dtype=torch.bfloat16, generator=g)
k = torch.randn(B, L, Hkv, D, device=dev, dtype=torch.bfloat16, generator=g)
v = torch.randn(B, L, Hkv, D, device=dev, dtype=torch.bfloat16, generator=g)
do = torch.randn(B, L, H, D, device=dev, dtype=torch.bfloat16, generator=g)
scale = D ** -0.5
st4 = K._st4
idx_cache = {}
def index_for(bm):
    if bm not in idx_cache:
        idx_cache[bm] = K.build_index(nocc_x, None, bm)
    return idx_cache[bm]
# 反向需要 lse/delta:用默认前向算一次
ref_idx = index_for(64)
o = torch.empty_like(q); lse = torch.empty((BH, L), device=dev, dtype=torch.float32)
K._fwd[((L + 63) // 64, BH)](q, k, v, *ref_idx, o, lse, *st4(q), *st4(k), *st4(o), ref_idx[0].stride(0), ref_idx[0].stride(1),
                            ref_idx[2].stride(0), ref_idx[2].stride(1), H, L, 0, 0, scale, 64, 64, D, REP, num_stages=1)
delta = torch.empty((BH, L), device=dev, dtype=torch.float32)
K._delta[((L + 63) // 64, BH)](o, do, delta, *st4(o), H, L, D, 64)
qs = (q.float() * scale).to(torch.bfloat16)

def run(cfg):
    if a.kernel in ("fwd", "dq"):
        BM, BN, NW, NS = cfg; idx = index_for(BM); NB = (L + BM - 1) // BM
        if a.kernel == "fwd":
            out = torch.empty_like(q); l2 = torch.empty((BH, L), device=dev, dtype=torch.float32)
            def fn():
                K._fwd[(NB, BH)](q, k, v, *idx, out, l2, *st4(q), *st4(k), *st4(out), idx[0].stride(0), idx[0].stride(1),
                                 idx[2].stride(0), idx[2].stride(1), H, L, 0, 0, scale, BM, BN, D, REP, num_warps=NW, num_stages=NS)
            return fn, lambda: out
        out = torch.empty_like(q)
        def fn():
            K._dq[(NB, BH)](q, k, v, do, *idx, lse, delta, out, *st4(q), *st4(k), *st4(do), idx[0].stride(0), idx[0].stride(1),
                            idx[2].stride(0), idx[2].stride(1), H, L, 0, 0, scale, BM, BN, D, REP, num_warps=NW, num_stages=NS)
        return fn, lambda: out
    BLK, BQ, NW, NS, SEG = cfg
    kidx, qlo, qhi = K.sorted_keys(nocc_x, SEG, BLK); NBK = kidx.shape[1] // BLK
    dk = torch.empty_like(k); dv = torch.empty_like(v)
    def fn():
        K._dkdv[(NBK, B * Hkv)](qs, k, v, do, nocc_x, kidx, qlo, qhi, lse, delta, dk, dv, *st4(qs), *st4(k), *st4(do), *st4(dk),
                                kidx.stride(0), kidx.stride(1), qhi.stride(0), qhi.stride(1), H, L, 0, 0, BLK, BQ, D, REP,
                                num_warps=NW, num_stages=NS)
    return fn, lambda: torch.cat([dk, dv], -1)

ref = None
for cs in a.configs.split(";"):
    cfg = tuple(int(x) for x in cs.split(","))
    try:
        fn, get = run(cfg)
        t0 = time.time(); fn(); torch.cuda.synchronize(); tc = time.time() - t0
        fn(); torch.cuda.synchronize(); ms = []
        for _ in range(a.iters):
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record(); fn(); e1.record(); torch.cuda.synchronize(); ms.append(e0.elapsed_time(e1))
        out = get().float()
        if ref is None:
            ref = out.clone(); cmp = "(参考)"
        else:
            cmp = "max|Δ| %.3e cos %.6f" % ((out - ref).abs().max().item(), F.cosine_similarity(out.flatten(), ref.flatten(), dim=0).item())
        print("%s %-22s %8.2f ms  (编译+首跑 %.1fs)  %s" % (a.kernel, cfg, statistics.median(ms), tc, cmp), flush=True)
    except Exception as ex:
        print("%s %-22s FAIL %s" % (a.kernel, cfg, str(ex).splitlines()[0][:160]), flush=True)
print("SWEEP_DONE")
