"""CUDA 前向核 vs Triton 前向核(需要 A100):同一索引表、同一 q/k/v,比较 O 与 LSE,并计时。"""
import argparse, json, os, statistics, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import torch, torch.nn.functional as F
from pte import kernel as K
from pte.visibility import expiry

ap = argparse.ArgumentParser()
ap.add_argument("--tokens", default="/home/lyy2/pte_bench_20260914/tokens_262144.json")
ap.add_argument("--L", type=int, action="append"); ap.add_argument("--W", type=int, default=512)
ap.add_argument("--bm", type=int, default=0, help="覆盖 FWD_BM(64/128)"); ap.add_argument("--warps", type=int, default=0)
a = ap.parse_args(); Ls = a.L or [4096, 32768]
if a.bm:
    K.FWD_BM = a.bm; K._fwd_resolved = True
K.fwd_block()
if a.warps:
    K.CUDA_FWD_WARPS = a.warps
dev = "cuda"; pool = json.load(open(a.tokens))
assert K.kernel_cuda.load() is not None, "CUDA 核未装载"
for L in Ls:
    for qlo in (0, 1500 if L >= 4096 else 0):
        ids = torch.tensor([pool[:L]], device=dev)
        index = K.Index((expiry(ids, a.W) + 1).to(torch.int32))
        H, Hkv, D = 16, 8, 128
        g = torch.Generator(device=dev).manual_seed(0)
        q = torch.randn(1, L - qlo, H, D, device=dev, dtype=torch.bfloat16, generator=g)
        k = torch.randn(1, L, Hkv, D, device=dev, dtype=torch.bfloat16, generator=g)
        v = torch.randn(1, L, Hkv, D, device=dev, dtype=torch.bfloat16, generator=g)
        outs = {}
        t128 = K.build_index(index.nocc_x, None, 128)                       # Triton 前向用 128 块表
        for name, tab, bm in (("triton", t128, 128), ("cuda", (index.fidx, index.fne, index.fcnt), index.fbm)):
            with torch.no_grad():
                o, lse = K._launch_fwd(q, k, v, D ** -0.5, *tab, qlo, bm)
            torch.cuda.synchronize(); ms = []
            for _ in range(5):
                e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                e0.record(); K._launch_fwd(q, k, v, D ** -0.5, *tab, qlo, bm); e1.record()
                torch.cuda.synchronize(); ms.append(e0.elapsed_time(e1))
            outs[name] = (o.float(), lse.float(), statistics.median(ms))
        (ot, lt, tt), (oc, lc, tc) = outs["triton"], outs["cuda"]
        do = (ot - oc).abs(); dl = (lt - lc).abs()
        cos = F.cosine_similarity(ot.flatten(), oc.flatten(), dim=0).item()
        nan = int(torch.isnan(oc).sum() + torch.isnan(lc).sum())
        print("L=%6d qlo=%4d: O max|Δ| %.3e 均|Δ| %.3e cos %.6f | LSE max|Δ| %.3e | NaN %d | Triton %.2f ms  CUDA %.2f ms (%.2fx)"
              % (L, qlo, do.max().item(), do.mean().item(), cos, dl.max().item(), nan, tt, tc, tt / tc), flush=True)
        assert nan == 0 and cos > 0.9999 and dl.max().item() < 2e-2, "CUDA 前向与 Triton 不一致"
print("CUDA_FWD_OK")
