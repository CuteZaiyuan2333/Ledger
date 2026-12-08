"""CUDA dq 核 vs Triton dq 核(需要 A100):同一 q/k/v/do、同一 lse/delta,比较 dq 并计时。"""
import argparse, json, os, statistics, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import torch, torch.nn.functional as F
from pte import kernel as K
from pte import kernel_cuda
from pte.visibility import expiry

ap = argparse.ArgumentParser()
ap.add_argument("--tokens", default="/home/lyy2/pte_bench_20260914/tokens_262144.json")
ap.add_argument("--L", type=int, action="append"); ap.add_argument("--W", type=int, default=512)
a = ap.parse_args(); Ls = a.L or [4096, 32768]
dev = "cuda"; pool = json.load(open(a.tokens))
assert kernel_cuda.load() is not None, "CUDA 核未装载"
K.fwd_block()
H, Hkv, D = 16, 8, 128; REP = H // Hkv; BH = H
def timeit(fn):
    fn(); torch.cuda.synchronize(); ms = []
    for _ in range(5):
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record(); fn(); e1.record(); torch.cuda.synchronize(); ms.append(e0.elapsed_time(e1))
    return statistics.median(ms)
for L in Ls:
    for qlo in (0, 1500 if L >= 4096 else 0):
        ids = torch.tensor([pool[:L]], device=dev)
        nocc_x = (expiry(ids, a.W) + 1).to(torch.int32).contiguous()
        index = K.Index(nocc_x)
        t64 = K.build_index(nocc_x, None, 64); t128 = K.build_index(nocc_x, None, 128)
        g = torch.Generator(device=dev).manual_seed(0)
        q = torch.randn(1, L - qlo, H, D, device=dev, dtype=torch.bfloat16, generator=g)
        k = torch.randn(1, L, Hkv, D, device=dev, dtype=torch.bfloat16, generator=g)
        v = torch.randn(1, L, Hkv, D, device=dev, dtype=torch.bfloat16, generator=g)
        do = torch.randn(1, L - qlo, H, D, device=dev, dtype=torch.bfloat16, generator=g)
        scale = D ** -0.5; LQ = L - qlo
        with torch.no_grad():
            o, lse = K._launch_fwd(q, k, v, scale, index.fidx, index.fne, index.fcnt, qlo, index.fbm)
        delta = torch.empty((BH, LQ), device=dev, dtype=torch.float32)
        K._delta[((LQ + 63) // 64, BH)](o, do, delta, *K._st4(o), H, LQ, D, 64)
        dq_t = torch.empty_like(q); dq_c = torch.empty_like(q)
        NB64 = (L + 63) // 64; Q064 = qlo // 64
        def triton_dq():
            K._dq[(NB64 - Q064, BH)](q, k, v, do, *t64, lse, delta, dq_t, *K._st4(q), *K._st4(k), *K._st4(do),
                                     t64[0].stride(0), t64[0].stride(1), t64[2].stride(0), t64[2].stride(1),
                                     H, L, qlo, Q064, scale, 64, 64, D, REP, num_warps=4, num_stages=3)
        NB128 = (L + 127) // 128; Q0128 = qlo // 128
        def cuda_dq():
            kernel_cuda.dq(q, k, v, do, *t128, lse, delta, dq_c, H, L, qlo, Q0128, REP, scale, 128, NB128 - Q0128)
        tt = timeit(triton_dq); tc = timeit(cuda_dq)
        d = (dq_t.float() - dq_c.float()).abs()
        cos = F.cosine_similarity(dq_t.float().flatten(), dq_c.float().flatten(), dim=0).item()
        nan = int(torch.isnan(dq_c).sum())
        print("L=%6d qlo=%4d: dq max|Δ| %.3e 均|Δ| %.3e cos %.6f | NaN %d | Triton %.2f ms  CUDA %.2f ms (%.2fx)"
              % (L, qlo, d.max().item(), d.mean().item(), cos, nan, tt, tc, tt / tc), flush=True)
        assert nan == 0 and cos > 0.9999, "CUDA dq 与 Triton 不一致"
print("CUDA_DQ_OK")
