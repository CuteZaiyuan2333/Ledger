"""int8 K/V 诊断(需要 A100):把「量化噪声」与「核实现」分开。
① 核级对拍:Triton 与 CUDA 的 int8 写入(与 bf16 写入后假量化比)、int8 读取(与反量化后的 bf16 表比);
② 行为对拍:bf16 槽表上做假量化(量化后立刻反量化写回,仍走已对拍的 bf16 核),分「只量 prefill 行」与
   「逐步写入行也量」(后者是真 int8 路径的数值孪生),与真 int8 核路径并排,在 teacher forcing 下对并行前向参考比 argmax/cos。"""
import argparse, json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import torch, torch.nn.functional as F
from pte.model import load_checkpoint
from pte import kernel, kernel_cuda
from pte.decode import Decoder

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", default="/home/lyy2/qwen3_0.6b_native.pt")
ap.add_argument("--tokens", default="/home/lyy2/pte_bench_20260914/tokens_262144.json")
ap.add_argument("--L0", type=int, default=1500); ap.add_argument("--steps", type=int, default=120)
a = ap.parse_args()
dev = "cuda"; pool = json.load(open(a.tokens))
m, cfg = load_checkpoint(a.ckpt, dev, torch.bfloat16); m.eval()
prompt = pool[:a.L0]; full = pool[:a.L0 + a.steps + 128]
with torch.no_grad():
    ref = m(torch.tensor([full], device=dev))[0].float()
hd, H, Hkv, W = cfg.head_dim, cfg.n_heads, cfg.n_kv_heads, cfg.window
scale = hd ** -0.5


def fq(x, group, smooth=None):
    """假量化:每(行, 头, group 维)absmax 对称 int8,再反量化;smooth 为每通道静态因子(先除后乘)。"""
    xf = x.float()
    if smooth is not None:
        xf = xf / smooth
    sh = xf.shape; xg = xf.reshape(*sh[:-1], sh[-1] // group, group)
    am = xg.abs().amax(-1, keepdim=True); inv = torch.where(am > 0, 127.0 / am, torch.zeros_like(am))
    y = ((xg * inv).round().clamp_(-127, 127) * am / 127.0).reshape(sh)
    if smooth is not None:
        y = y * smooth
    return y.to(x.dtype)


def smooth_from_gain(gk):
    """k_norm 增益按 RoPE 配对取大:同一对内两维共用一个静态因子,旋转与因子可交换。"""
    g = gk.float().abs(); gp = torch.maximum(g[:hd // 2], g[hd // 2:])
    return torch.cat([gp, gp]).clamp_min(1e-3)


def rel(x, y):
    return ((x.float() - y.float()).norm() / y.float().norm()).item()


# ---------------------------------------------------------------- ① 核级对拍
with torch.no_grad():
    l0 = m.layers[0]; gq, gk = l0.q_norm.weight, l0.k_norm.weight
    torch.manual_seed(0)
    q = (torch.randn(1, H, hd, device=dev) * 2).bfloat16(); k = (torch.randn(1, Hkv, hd, device=dev) * 3).bfloat16(); v = torch.randn(1, Hkv, hd, device=dev).bfloat16()
    cos, sin = m.rope_tables(4096, dev)
    t = torch.tensor([1000], device=dev); new = torch.tensor([5], device=dev)
    Kb = torch.zeros(1, 16, Hkv, hd, device=dev, dtype=torch.bfloat16); Vb = torch.zeros_like(Kb)
    K8 = torch.zeros(1, 16, Hkv, hd, device=dev, dtype=torch.int8); V8 = torch.zeros_like(K8)
    Ks = torch.zeros(1, 16, Hkv, device=dev); Vs = torch.zeros_like(Ks)
    qs_b = torch.empty(1, H, hd, device=dev, dtype=torch.bfloat16); qs_8 = torch.empty_like(qs_b)
    ksm = smooth_from_gain(gk).contiguous(); kinv = (1.0 / ksm).contiguous()
    kernel.decode_prepare(q, k, v, gq, gk, cos, sin, t, new, Kb, Vb, qs_b, scale, cfg.rms_eps)
    kernel.decode_prepare(q, k, v, gq, gk, cos, sin, t, new, K8, V8, qs_8, scale, cfg.rms_eps, Ks, Vs, ksm, kinv)
    kd = K8[0, 5].float() * Ks[0, 5][:, None] * ksm; vd = V8[0, 5].float() * Vs[0, 5][:, None]   # 表里存的是 K/ksm
    kr = fq(Kb[0, 5], hd, ksm).float(); vr = fq(Vb[0, 5], hd).float()
    print("① Triton 写入(int8 含平滑):q(int8)=q(bf16)·ksm 相对 %.2e | K int8反量化 vs bf16假量化(平滑) max|Δ| %.2e(尺度中位 %.2e)相对 %.4f | V max|Δ| %.2e(%.2e)相对 %.4f | 量化本身相对误差 K %.4f(不平滑 %.4f) V %.4f"
          % (rel(qs_8, (qs_b.float() * ksm).bfloat16()), (kd - kr).abs().max(), Ks[0, 5].median(), rel(kd, kr), (vd - vr).abs().max(), Vs[0, 5].median(), rel(vd, vr),
             rel(kr, Kb[0, 5]), rel(fq(Kb[0, 5], hd), Kb[0, 5]), rel(vr, Vb[0, 5])), flush=True)
    fd = kernel_cuda.FusedDecode(dev)
    qkvbuf = torch.cat([q[0], k[0], v[0]], 0).reshape(-1).contiguous()
    in6 = torch.tensor([0, 1000, 5, 15, 15, 15], device=dev)
    pos = torch.full((16,), -1, device=dev, dtype=torch.long); latest = torch.zeros(16, dtype=torch.bool, device=dev)
    Kc = torch.zeros(16, Hkv, hd, device=dev, dtype=torch.bfloat16); Vc = torch.zeros_like(Kc)
    K8c = torch.zeros(16, Hkv, hd, device=dev, dtype=torch.int8); V8c = torch.zeros_like(K8c)
    Ksc = torch.zeros(16, Hkv, device=dev); Vsc = torch.zeros_like(Ksc)
    qo_b = torch.empty(H, hd, device=dev, dtype=torch.bfloat16); qo_8 = torch.empty_like(qo_b)
    fd.qk_rope_slot(qkvbuf, gq, gk, cos, sin, in6, Kc, Vc, Kc, Vc, ksm, qo_b, pos, latest, H, Hkv, False, False)
    fd.qk_rope_slot(qkvbuf, gq, gk, cos, sin, in6, K8c, V8c, Ksc, Vsc, ksm, qo_8, pos, latest, H, Hkv, False, True)
    torch.cuda.synchronize()
    kdc = K8c[5].float() * Ksc[5][:, None] * ksm; vdc = V8c[5].float() * Vsc[5][:, None]
    print("① CUDA 写入(int8 含平滑):q(bf16) 对 Triton(÷scale) 相对 %.2e,q(int8)=q(bf16)·ksm 相对 %.2e | K bf16 对 Triton 相对 %.2e | K int8反量化 vs 假量化(平滑) max|Δ| %.2e 相对 %.4f | V max|Δ| %.2e 相对 %.4f"
          % (rel(qo_b.float() * scale, qs_b[0]), rel(qo_8, (qo_b.float() * ksm).bfloat16()), rel(Kc[5], Kb[0, 5]), (kdc - fq(Kc[5], hd, ksm).float()).abs().max(), rel(kdc, fq(Kc[5], hd, ksm)),
             (vdc - fq(Vc[5], hd).float()).abs().max(), rel(vdc, fq(Vc[5], hd))), flush=True)
    # 读取:prefill 后的真 int8 槽表(第 0 层),int8 核 vs 反量化成 bf16 表的 bf16 核
    cap = Decoder.capacity([full], W)
    dec8 = Decoder(m, 1, cap, fused=False, kv_int8=True, graph=False); dec8.prefill([prompt])
    K8p, V8p, Ksp, Vsp = dec8.K[0], dec8.V[0], dec8.Ks[0], dec8.Vs[0]
    Kd = (K8p.float() * Ksp[..., None]).bfloat16(); Vd = (V8p.float() * Vsp[..., None]).bfloat16()
    tt = torch.tensor([dec8.t[0]], device=dev)
    vis = dec8.fr.visible(tt)
    qs = (torch.randn(1, H, hd, device=dev) * 0.3).bfloat16()
    o8 = kernel.decode_attention(qs, K8p, V8p, vis, scale, dec8.scratch, prescaled=True, Ks=Ksp, Vs=Vsp).clone()
    ob = kernel.decode_attention(qs, Kd, Vd, vis, scale, dec8.scratch, prescaled=True).clone()
    print("① Triton 读取(可见 %d 槽):int8 核 vs bf16 核(反量化表) max|Δ| %.2e 相对 %.2e cos %.6f" % (int(vis.sum()), (o8.float() - ob.float()).abs().max(), rel(o8, ob),
          F.cosine_similarity(o8.float().flatten(), ob.float().flatten(), dim=0)), flush=True)
    REP = H // Hkv; ns = max(1, min(64, -(-K8p.shape[1] // 256)))
    part = torch.zeros(Hkv, ns, REP, hd + 2, device=dev); counter = torch.zeros(Hkv, device=dev, dtype=torch.int32)
    oc8 = torch.zeros(H * hd, device=dev, dtype=torch.bfloat16); ocb = torch.zeros_like(oc8)
    d = dec8.fr.dummy; in6p = torch.tensor([0, dec8.t[0], d, d, d, d], device=dev)
    qu = (qs[0].float() / scale).bfloat16().contiguous()                     # CUDA 核在核内乘 scale
    fd.attn(qu, K8p[0], V8p[0], Ksp[0], Vsp[0], dec8.fr.pos[0], dec8.fr.latest[0], in6p, part, counter, oc8, Hkv, REP, K8p.shape[1], ns, W, scale, True)
    fd.attn(qu, Kd[0], Vd[0], Kd[0], Vd[0], dec8.fr.pos[0], dec8.fr.latest[0], in6p, part, counter, ocb, Hkv, REP, K8p.shape[1], ns, W, scale, False)
    torch.cuda.synchronize()
    print("① CUDA 读取:int8 核 vs bf16 核(反量化表) max|Δ| %.2e 相对 %.2e | CUDA bf16 vs Triton bf16 相对 %.2e | CUDA int8 vs Triton int8 相对 %.2e"
          % ((oc8.float() - ocb.float()).abs().max(), rel(oc8, ocb), rel(ocb, ob.flatten()), rel(oc8, o8.flatten())), flush=True)
    del dec8; torch.cuda.empty_cache()

# ---------------------------------------------------------------- ② 行为对拍
_orig_prep = kernel.decode_prepare
FAKE = {}


def _patched(q, k, v, gq, gk, cos, sin, t, new, K, V, qs, scale, eps, Ks=None, Vs=None, qm=None, km=None):
    _orig_prep(q, k, v, gq, gk, cos, sin, t, new, K, V, qs, scale, eps, Ks, Vs, qm, km)
    if FAKE:
        b = torch.arange(K.shape[0], device=K.device)
        if FAKE.get("kgroup"):
            K[b, new] = fq(K[b, new], FAKE["kgroup"], smooth_from_gain(gk) if FAKE.get("ksmooth") else None)
        if FAKE.get("vgroup"):
            V[b, new] = fq(V[b, new], FAKE["vgroup"])


kernel.decode_prepare = _patched


def run(kv_int8=False, kgroup=None, vgroup=None, ksmooth=False, steprows=False):
    global FAKE
    dec = Decoder(m, 1, Decoder.capacity([full], W), fused=False, kv_int8=kv_int8, graph=False)
    dec.prefill([prompt])
    with torch.no_grad():
        for l in range(cfg.n_layers):
            if kgroup:
                dec.K[l].copy_(fq(dec.K[l], kgroup, smooth_from_gain(m.layers[l].k_norm.weight) if ksmooth else None))
            if vgroup:
                dec.V[l].copy_(fq(dec.V[l], vgroup))
    FAKE = dict(kgroup=kgroup, vgroup=vgroup, ksmooth=ksmooth) if steprows else {}
    outs = []
    for s in range(a.steps):
        t = dec.t[0]
        outs.append(dec.step([full[t]])[0].clone())
    FAKE = {}
    del dec; torch.cuda.empty_cache()
    return torch.stack(outs)


configs = [("bf16 基线", {}),
           ("K/行+V/行,只量 prefill 行", dict(kgroup=hd, vgroup=hd)),
           ("K/行+V/行,含逐步写入行(=int8 孪生)", dict(kgroup=hd, vgroup=hd, steprows=True)),
           ("K/16维组+V/行,含逐步", dict(kgroup=16, vgroup=hd, steprows=True)),
           ("K/32维组+V/32维组,含逐步", dict(kgroup=32, vgroup=32, steprows=True)),
           ("K/16维组+V/16维组,含逐步", dict(kgroup=16, vgroup=16, steprows=True)),
           ("K平滑/行+V/行,含逐步", dict(kgroup=hd, vgroup=hd, ksmooth=True, steprows=True)),
           ("K平滑/32维组+V/32维组,含逐步", dict(kgroup=32, vgroup=32, ksmooth=True, steprows=True)),
           ("真 int8 核(K平滑/行+V/行)", dict(kv_int8=True))]
base = None
for name, kw in configs:
    lg = run(**kw)
    if base is None:
        base = lg
    agree = [int(lg[s].argmax() == ref[a.L0 + s].argmax()) for s in range(a.steps)]
    cs = [F.cosine_similarity(lg[s], ref[a.L0 + s], dim=0).item() for s in range(a.steps)]
    cb = [F.cosine_similarity(lg[s], base[s], dim=0).item() for s in range(a.steps)]
    ab = [int(lg[s].argmax() == base[s].argmax()) for s in range(a.steps)]
    bad = [(s, round(c, 3)) for s, c in enumerate(cb) if c < 0.99][:8]
    print("%-34s 对参考:argmax %.4f cos均 %.5f cos最小 %.4f | 对基线:argmax %.4f cos最小 %.4f 第0步 %.5f | cos<0.99 的步 %d 个 %s"
          % (name, sum(agree) / len(agree), sum(cs) / len(cs), min(cs), sum(ab) / len(ab), min(cb), cb[0], sum(c < 0.99 for c in cb), bad), flush=True)
print("INT8_DIAG_DONE")
