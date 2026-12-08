"""持久核逐阶段对拍(需要 A100):同一状态下,逐层融合核跑第 0 层 vs 持久核只跑 1 层,比较 qkv / K,V 槽 / o / a / h 各缓冲。"""
import json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import torch, torch.nn.functional as F
from pte.model import load_checkpoint
from pte.decode import Decoder
pool = json.load(open("/home/lyy2/pte_bench_20260914/tokens_262144.json"))
m, cfg = load_checkpoint("/home/lyy2/qwen3_0.6b_native.pt", "cuda", torch.bfloat16); m.eval()
prompt = pool[:1500]; tok = pool[1500]
H, Hkv, hd = cfg.n_heads, cfg.n_kv_heads, cfg.head_dim
kv_int8 = int(sys.argv[1]) if len(sys.argv) > 1 else 0
w8 = int(sys.argv[2]) if len(sys.argv) > 2 else 0
decs = []
for persistent in (False, True):
    dec = Decoder(m, 1, Decoder.capacity([prompt], cfg.window, 8), fused=True, persistent=persistent, graph=False, kv_int8=bool(kv_int8), w_int8=bool(w8))
    dec.prefill([prompt])
    new, old, dead = dec.fr.plan(dec.t, [tok]); d = dec.fr.dummy
    dec._in.copy_(torch.tensor([[tok, dec.t[0], new[0], old[0] if old[0] >= 0 else d, dead[0][0] if len(dead[0]) > 0 else d, dead[0][1] if len(dead[0]) > 1 else d]], dtype=torch.long))
    decs.append(dec)
A, B = decs
def rel(x, y):
    return ((x.float() - y.float()).norm() / (y.float().norm() + 1e-30)).item()
with torch.no_grad():
    in6 = A._in[0]; fd = A._fd; layer = m.layers[0]
    A.hbuf.copy_(m.embed.weight.index_select(0, in6[0:1])[0])
    K, V = A.K[0][0], A.V[0][0]; Ks = A.Ks[0][0] if kv_int8 else K; Vs = A.Vs[0][0] if kv_int8 else V; ksm = A.qm[0] if kv_int8 else A.cos
    pos, latest = A.fr.pos[0], A.fr.latest[0]
    if w8:
        (wqkv, sqkv), (wo, so), (wgu, sgu), (wd, sd) = A._w8[0]
    else:
        wqkv, wo, wgu, wd = layer.qkv.weight, layer.o_proj.weight, layer.ffn.gate_up.weight, layer.ffn.down.weight; sqkv = so = sgu = sd = None
    fd.qkv_gemv(A.hbuf, wqkv, A.qkvbuf, sqkv)
    qkvA = A.qkvbuf.clone()
    fd.qk_rope_slot(A.qkvbuf, layer.q_norm.weight, layer.k_norm.weight, A.cos, A.sin, in6, K, V, Ks, Vs, ksm, A.qs[0], pos, latest, H, Hkv, True, bool(kv_int8))
    fd.attn(A.qs[0], K, V, Ks, Vs, pos, latest, in6, A.part, A.counter, A.obuf, Hkv, H // Hkv, K.shape[0], A.fns, cfg.window, A.scale, bool(kv_int8))
    oA = A.obuf.clone()
    fd.gemv_res(A.hbuf, wo, A.obuf, so); h3A = A.hbuf.clone()
    fd.gateup_silu(A.hbuf, layer.ffn_norm.weight, wgu, A.abuf, sgu); aA = A.abuf.clone()
    fd.gemv_res(A.hbuf, wd, A.abuf, sd); hA = A.hbuf.clone()
    torch.cuda.synchronize()
    in6 = B._in[0]; fdB = B._fd
    B.hbuf.copy_(m.embed.weight.index_select(0, in6[0:1])[0])
    B.bar.zero_()
    K0 = B.K[0][0]
    fdB.step(B.lw, 1, B.hbuf, B.qkvbuf, B.obuf, B.abuf, B.part, B.counter, B.bar, in6, B.fr.pos[0], B.fr.latest[0], B.cos, B.sin, H, Hkv, cfg.d_model, cfg.d_ff,
             K0.stride(0), K0.stride(1), K0.shape[0], B.fns, cfg.window, B.scale, cfg.rms_eps, B.w_int8, B.kv_int8, B.fns * Hkv)
    torch.cuda.synchronize()
    nw = int(in6[2])
    print("bar 终态", B.bar.tolist(), "pos[new]", int(A.fr.pos[0][nw]), int(B.fr.pos[0][nw]), "latest[new]", int(A.fr.latest[0][nw]), int(B.fr.latest[0][nw]))
    print("S1 qkv     相对差 %.3e" % rel(B.qkvbuf, qkvA))
    print("S2 K[new]  相对差 %.3e  V[new] %.3e" % (rel(B.K[0][0, nw], A.K[0][0, nw]), rel(B.V[0][0, nw], A.V[0][0, nw])))
    if kv_int8:
        print("   Ks[new] %.3e Vs[new] %.3e" % (rel(B.Ks[0][0, nw], A.Ks[0][0, nw]), rel(B.Vs[0][0, nw], A.Vs[0][0, nw])))
    print("S2 o       相对差 %.3e  cos %.6f" % (rel(B.obuf, oA), F.cosine_similarity(B.obuf.float(), oA.float(), dim=0).item()))
    print("S4 a       相对差 %.3e" % rel(B.abuf, aA))
    print("S5 h       相对差 %.3e  cos %.6f" % (rel(B.hbuf, hA), F.cosine_similarity(B.hbuf.float(), hA.float(), dim=0).item()))
    print("counter", B.counter.tolist())
    # 实验 1:同一输入再跑一次(若栅栏/可见性有问题,第二次读到的 qkv 已是完整的)
    B.hbuf.copy_(m.embed.weight.index_select(0, in6[0:1])[0]); B.bar.zero_()
    fdB.step(B.lw, 1, B.hbuf, B.qkvbuf, B.obuf, B.abuf, B.part, B.counter, B.bar, in6, B.fr.pos[0], B.fr.latest[0], B.cos, B.sin, H, Hkv, cfg.d_model, cfg.d_ff,
             K0.stride(0), K0.stride(1), K0.shape[0], B.fns, cfg.window, B.scale, cfg.rms_eps, B.w_int8, B.kv_int8, B.fns * Hkv)
    torch.cuda.synchronize()
    print("再跑一次: K[new] %.3e V[new] %.3e o cos %.6f h cos %.6f" % (rel(B.K[0][0, nw], A.K[0][0, nw]), rel(B.V[0][0, nw], A.V[0][0, nw]),
          F.cosine_similarity(B.obuf.float(), oA.float(), dim=0).item(), F.cosine_similarity(B.hbuf.float(), hA.float(), dim=0).item()))
    # 实验 2:只用 8 个块(ns=1,每头一块)
    for ns1 in (1, 4):
        part1 = torch.zeros(Hkv, ns1, H // Hkv, hd + 2, device="cuda")
        B.hbuf.copy_(m.embed.weight.index_select(0, in6[0:1])[0]); B.bar.zero_()
        fdB.step(B.lw, 1, B.hbuf, B.qkvbuf, B.obuf, B.abuf, part1, B.counter, B.bar, in6, B.fr.pos[0], B.fr.latest[0], B.cos, B.sin, H, Hkv, cfg.d_model, cfg.d_ff,
                 K0.stride(0), K0.stride(1), K0.shape[0], ns1, cfg.window, B.scale, cfg.rms_eps, B.w_int8, B.kv_int8, ns1 * Hkv)
        torch.cuda.synchronize()
        print("ns=%d(%d 块): K[new] %.3e V[new] %.3e o cos %.6f h cos %.6f bar %s" % (ns1, ns1 * Hkv, rel(B.K[0][0, nw], A.K[0][0, nw]), rel(B.V[0][0, nw], A.V[0][0, nw]),
              F.cosine_similarity(B.obuf.float(), oA.float(), dim=0).item(), F.cosine_similarity(B.hbuf.float(), hA.float(), dim=0).item(), B.bar.tolist()))
    # 计时分解:栅栏 / GEMV / 注意力(28 层,同一输入反复跑,状态写入幂等)
    import statistics
    def timeit(dbg, nl=cfg.n_layers, w8=None):
        ms = []
        for i in range(12):
            B.bar.zero_()
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record()
            fdB.step(B.lw, nl, B.hbuf, B.qkvbuf, B.obuf, B.abuf, B.part, B.counter, B.bar, in6, B.fr.pos[0], B.fr.latest[0], B.cos, B.sin, H, Hkv, cfg.d_model, cfg.d_ff,
                     K0.stride(0), K0.stride(1), K0.shape[0], B.fns, cfg.window, B.scale, cfg.rms_eps, B.w_int8, B.kv_int8, B.fns * Hkv, dbg)
            e1.record(); torch.cuda.synchronize(); ms.append(e0.elapsed_time(e1))
        return statistics.median(ms[2:])
    full, no_gemv, no_attn, only_bar = timeit(0), timeit(1), timeit(2), timeit(3)
    print("持久核 28 层: 全部 %.3f ms | 无 GEMV %.3f | 无注意力 %.3f | 只剩栅栏 %.3f ⟹ 每层栅栏 %.1f µs、GEMV %.1f µs、注意力 %.1f µs"
          % (full, no_gemv, no_attn, only_bar, only_bar / cfg.n_layers * 1e3, (full - no_gemv) / cfg.n_layers * 1e3, (full - no_attn) / cfg.n_layers * 1e3))
    print("持久核 1 层 全部 %.3f ms;0 层 %.3f ms" % (timeit(0, 1), timeit(0, 0)))
    # 时间线:块 0 各阶段耗时、栅栏等待;第 0 层各栅栏的到达时刻离散度
    nb = B.fns * Hkv; nl = cfg.n_layers
    ts = torch.zeros(nl * 12 + 5 * nb + 8, dtype=torch.int64, device="cuda")
    B.bar.zero_()
    fdB.step(B.lw, nl, B.hbuf, B.qkvbuf, B.obuf, B.abuf, B.part, B.counter, B.bar, in6, B.fr.pos[0], B.fr.latest[0], B.cos, B.sin, H, Hkv, cfg.d_model, cfg.d_ff,
             K0.stride(0), K0.stride(1), K0.shape[0], B.fns, cfg.window, B.scale, cfg.rms_eps, B.w_int8, B.kv_int8, nb, 4, ts)
    torch.cuda.synchronize(); T = ts.cpu().numpy()
    names = ["S1 算", "栅1 等", "S2 算", "栅2 等", "S3 算", "栅3 等", "S4 算", "栅4 等", "S5 算", "栅5 等", "尾"]
    tot = [0.0] * 11
    for l in range(1, nl):                                   # 第 0 层含预热,从第 1 层起统计
        st = T[l * 12: l * 12 + 12]
        d = [st[1] - st[0], st[2] - st[1], st[3] - st[2], st[4] - st[3], st[5] - st[4], st[6] - st[5], st[7] - st[6], st[8] - st[7], st[9] - st[8], st[10] - st[9], st[11] - st[10]]
        for i in range(11): tot[i] += d[i]
    print("块 0 逐层均值(µs):" + " ".join("%s %.1f" % (n, v / (nl - 1) / 1e3) for n, v in zip(names, tot)) + " | 层合计 %.1f" % (sum(tot) / (nl - 1) / 1e3))
    for k in range(5):
        arr = T[nl * 12 + k * nb: nl * 12 + (k + 1) * nb]
        print("第 0 层栅栏 %d:到达离散(最晚−最早) %.1f µs,块 0 到达后 %.1f µs 通过(块 0 通过时刻 − 最晚到达 = 纯栅栏 %.1f µs)"
              % (k + 1, (arr.max() - arr.min()) / 1e3, (T[(2 * k + 1)] - arr[0]) / 1e3, (T[2 * k + 1] - arr.max()) / 1e3))
print("PERSIST_DIAG_DONE")
