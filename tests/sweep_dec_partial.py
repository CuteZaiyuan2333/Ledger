"""批量解码注意力核(Triton _dec_partial)的配置扫描(需要 A100):BN × warp 数 × 段数 × split ns × int8 反量化路径,
真实槽表(0.6B 第 0 层,prefill 后按 rep 复制成 B 行),每配置 20 次取中位,报 ms 与按存活槽算的 GB/s,并与默认配置比 cos。"""
import argparse, json, os, statistics, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import torch, torch.nn.functional as F
from pte import kernel
from pte.model import load_checkpoint
from pte.decode import Decoder

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", default="/home/lyy2/qwen3_0.6b_native.pt")
ap.add_argument("--tokens", default="/home/lyy2/pte_bench_20260914/tokens_262144.json")
ap.add_argument("--ctx", type=int, default=32768); ap.add_argument("--batch", type=int, default=64); ap.add_argument("--int8", type=int, default=0)
ap.add_argument("--configs", default="64,4,2;64,8,2;128,4,2;128,8,2;128,8,3;256,8,2;256,8,3;64,4,3")
ap.add_argument("--ns", default="1,2,4")
a = ap.parse_args()
dev = "cuda"; pool = json.load(open(a.tokens))
m, cfg = load_checkpoint(a.ckpt, dev, torch.bfloat16, hidden_only=True); m.eval()
B = a.batch; prompt = pool[:a.ctx]
dec = Decoder(m, B, Decoder.capacity([prompt], cfg.window, 8), max_pos=a.ctx + 64, fused=False, kv_int8=bool(a.int8)); dec.prefill([prompt], rep=B)
H, Hkv, hd = cfg.n_heads, cfg.n_kv_heads, cfg.head_dim; REP = H // Hkv; scale = hd ** -0.5
K, V = dec.K[0], dec.V[0]; Ks = dec.Ks[0] if a.int8 else None; Vs = dec.Vs[0] if a.int8 else None
t = torch.tensor(dec.t, device=dev); vis = dec.fr.visible(t)
alive = int(vis[0].sum()); cap = K.shape[1]
qs = (torch.randn(B, H, hd, device=dev) * 0.3).bfloat16()
kvb = B * alive * Hkv * hd * (1 if a.int8 else 2) * 2 + (B * alive * Hkv * 4 * 2 if a.int8 else 0)
print("B=%d ctx=%d int8=%d 槽表 cap %d 存活 %d;每层 KV 有效字节 %.2f GB(按存活槽)" % (B, a.ctx, a.int8, cap, alive, kvb / 1e9), flush=True)
ref = None
for ns in [int(x) for x in a.ns.split(",")]:
    scratch = kernel.DecodeScratch(B, Hkv, REP, hd, ns, dev)
    for cs in a.configs.split(";"):
        BN, NW, NS = [int(x) for x in cs.split(",")]
        for i8bf in ([False, True] if a.int8 else [False]):
            try:
                fn = lambda: kernel.decode_attention(qs, K, V, vis, scale, scratch, bn=BN, prescaled=True, Ks=Ks, Vs=Vs, warps=NW, stages=NS, i8bf=i8bf)
                out = fn().clone(); torch.cuda.synchronize()
                ms = []
                for _ in range(20):
                    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    e0.record(); fn(); e1.record(); torch.cuda.synchronize(); ms.append(e0.elapsed_time(e1))
                med = statistics.median(ms)
                if ref is None:
                    ref = out; cmp = "(参考)"
                else:
                    cmp = "cos %.6f" % F.cosine_similarity(out.float().flatten(), ref.float().flatten(), dim=0).item()
                print("ns=%d BN=%3d warps=%d stages=%d i8bf=%d: %7.3f ms  %6.0f GB/s  %s" % (ns, BN, NW, NS, int(i8bf), med, kvb / med / 1e6, cmp), flush=True)
            except Exception as ex:
                print("ns=%d BN=%3d warps=%d stages=%d i8bf=%d: FAIL %s" % (ns, BN, NW, NS, int(i8bf), str(ex).splitlines()[0][:100]), flush=True)
print("SWEEP_DEC_PARTIAL_DONE")
