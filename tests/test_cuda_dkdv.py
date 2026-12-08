"""CUDA dk/dv 核 vs Triton dk/dv 核(需要 A100):同一 q/k/v/do、同一 lse/delta,比较 dk、dv 并计时。"""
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
        seg = min(K.SEG, 1024) if L < 32768 else K.SEG
        k64 = K.sorted_keys(nocc_x, seg, 64); k128 = K.sorted_keys(nocc_x, seg, 128)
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
        qs = (q.float() * (scale * K._LOG2E)).to(torch.bfloat16)
        dk_t = torch.empty_like(k); dv_t = torch.empty_like(v); dk_c = torch.empty_like(k); dv_c = torch.empty_like(v)
        kidx, kqlo, kqhi = k64
        def triton_dkdv():
            K._dkdv[(kidx.shape[1] // 64, Hkv)](qs, k, v, do, nocc_x, kidx, kqlo, kqhi, lse, delta, dk_t, dv_t,
                                                lse, k, v, *K._st4(k), 0, dk_t, dv_t,
                                                *K._st4(qs), *K._st4(k), *K._st4(do), *K._st4(dk_t),
                                                kidx.stride(0), kidx.stride(1), kqhi.stride(0), kqhi.stride(1),
                                                H, L, qlo, qlo // 64, 64, 64, D, REP, num_warps=4, num_stages=2)
        kidx2, kqlo2, kqhi2 = k128
        t64q = K.build_index(nocc_x, None, 64)
        dq_t = torch.empty_like(q)
        def triton_dq():
            NB64 = (L + 63) // 64; Q064 = qlo // 64
            K._dq[(NB64 - Q064, BH)](q, k, v, do, *t64q, lse, delta, dq_t, lse, k, v, *K._st4(k), 0, *K._st4(q), *K._st4(k), *K._st4(do),
                                     t64q[0].stride(0), t64q[0].stride(1), t64q[2].stride(0), t64q[2].stride(1),
                                     H, L, qlo, Q064, scale, 64, 64, D, REP, num_warps=4, num_stages=3)
        def cuda_dkdv():
            kernel_cuda.dkdv(qs, k, v, do, nocc_x, kidx2, kqlo2, kqhi2, lse, delta, dk_c, dv_c, H, L, qlo, qlo // 64, REP)
        dqacc = torch.zeros((1, LQ, H, D), device=dev, dtype=torch.float32)
        def cuda_fused():
            dqacc.zero_()
            kernel_cuda.dkdv(qs, k, v, do, nocc_x, kidx2, kqlo2, kqhi2, lse, delta, dk_c, dv_c, H, L, qlo, qlo // 64, REP, dqacc)
        tt = timeit(triton_dkdv); tq = timeit(triton_dq); tc = timeit(cuda_dkdv)
        line = "L=%6d qlo=%4d:" % (L, qlo)
        okall = True
        for name, x, y in (("dk", dk_t, dk_c), ("dv", dv_t, dv_c)):
            d = (x.float() - y.float()).abs(); cos = F.cosine_similarity(x.float().flatten(), y.float().flatten(), dim=0).item()
            nan = int(torch.isnan(y).sum()); okall &= nan == 0 and cos > 0.9999
            line += " %s max|Δ| %.3e 均|Δ| %.3e cos %.6f NaN %d |" % (name, d.max().item(), d.mean().item(), cos, nan)
        print(line + " Triton dkdv %.2f ms  CUDA dkdv %.2f ms (%.2fx)" % (tt, tc, tt / tc), flush=True)
        tf = timeit(cuda_fused)
        dq_c = (dqacc * scale).to(torch.bfloat16)
        d = (dq_t.float() - dq_c.float()).abs(); cos = F.cosine_similarity(dq_t.float().flatten(), dq_c.float().flatten(), dim=0).item()
        nan = int(torch.isnan(dq_c).sum()); okall &= nan == 0 and cos > 0.9999
        print("            融合 dq: max|Δ| %.3e 均|Δ| %.3e cos %.6f NaN %d | Triton dq+dkdv %.2f ms  CUDA 融合 %.2f ms (%.2fx)"
              % (d.max().item(), d.mean().item(), cos, nan, tt + tq, tf, (tt + tq) / tf), flush=True)
        assert okall, "CUDA dk/dv/dq 与 Triton 不一致"
print("CUDA_DKDV_OK")
