"""int4 K/V 的假量化孪生(需要 A100):bf16 核 + 把 prefill 行与逐步写入行都按方案量化再反量化写回,
teacher forcing 120 步对并行前向参考比 argmax/cos/KL。方案维度:位宽 4/8、组大小、对称/非对称、K 是否增益平滑。"""
import argparse, json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import torch, torch.nn.functional as F
from pte.model import load_checkpoint
from pte import kernel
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
hd, W = cfg.head_dim, cfg.window


def fq(x, bits, group, sym=True, smooth=None):
    xf = x.float()
    if smooth is not None:
        xf = xf / smooth
    sh = xf.shape; xg = xf.reshape(*sh[:-1], sh[-1] // group, group)
    if sym:
        qmax = 2 ** (bits - 1) - 1
        am = xg.abs().amax(-1, keepdim=True); sc = torch.where(am > 0, am / qmax, torch.ones_like(am))
        y = (xg / sc).round().clamp_(-qmax, qmax) * sc
    else:
        levels = 2 ** bits - 1
        mn = xg.amin(-1, keepdim=True); mx = xg.amax(-1, keepdim=True)
        sc = torch.where(mx > mn, (mx - mn) / levels, torch.ones_like(mx))
        y = ((xg - mn) / sc).round().clamp_(0, levels) * sc + mn
    y = y.reshape(sh)
    if smooth is not None:
        y = y * smooth
    return y.to(x.dtype)


def smooth_from_gain(gk):
    g = gk.float().abs(); gp = torch.maximum(g[:hd // 2], g[hd // 2:])
    return torch.cat([gp, gp]).clamp_min(1e-3)


_orig_prep = kernel.decode_prepare
FAKE = {}


def _patched(q, k, v, gq, gk, cos, sin, t, new, K, V, qs, scale, eps, Ks=None, Vs=None, qm=None, km=None):
    _orig_prep(q, k, v, gq, gk, cos, sin, t, new, K, V, qs, scale, eps, Ks, Vs, qm, km)
    if FAKE:
        b = torch.arange(K.shape[0], device=K.device)
        kq, vq = FAKE["k"], FAKE["v"]
        if kq:
            K[b, new] = fq(K[b, new], kq[0], kq[1], kq[2], smooth_from_gain(gk) if kq[3] else None)
        if vq:
            V[b, new] = fq(V[b, new], vq[0], vq[1], vq[2])


kernel.decode_prepare = _patched


def run(kq=None, vq=None):
    """kq/vq = (bits, group, sym, smooth) 或 None。"""
    global FAKE
    dec = Decoder(m, 1, Decoder.capacity([full], W), fused=False, kv_int8=False, graph=False)
    dec.prefill([prompt])
    with torch.no_grad():
        for l in range(cfg.n_layers):
            if kq:
                dec.K[l].copy_(fq(dec.K[l], kq[0], kq[1], kq[2], smooth_from_gain(m.layers[l].k_norm.weight) if kq[3] else None))
            if vq:
                dec.V[l].copy_(fq(dec.V[l], vq[0], vq[1], vq[2]))
    FAKE = dict(k=kq, v=vq)
    outs = []
    for s in range(a.steps):
        t = dec.t[0]
        outs.append(dec.step([full[t]])[0].clone())
    FAKE = {}
    del dec; torch.cuda.empty_cache()
    return torch.stack(outs)


configs = [("bf16 基线", None, None),
           ("int8 现役:K平滑/行 sym + V/行 sym", (8, hd, True, True), (8, hd, True, False)),
           ("K平滑/32 int4 sym + V/32 int4 sym", (4, 32, True, True), (4, 32, True, False)),
           ("K平滑/16 int4 sym + V/16 int4 sym", (4, 16, True, True), (4, 16, True, False)),
           ("K平滑/32 int4 asym + V/32 int4 asym", (4, 32, False, True), (4, 32, False, False)),
           ("K平滑/16 int4 asym + V/16 int4 asym", (4, 16, False, True), (4, 16, False, False)),
           ("K平滑/行 int8 + V/32 int4 asym", (8, hd, True, True), (4, 32, False, False)),
           ("K平滑/16 int4 asym + V/行 int8", (4, 16, False, True), (8, hd, True, False)),
           ("K平滑/32 int4 asym + V/行 int8", (4, 32, False, True), (8, hd, True, False)),
           ("K不平滑/16 int4 asym + V/16 int4 asym", (4, 16, False, False), (4, 16, False, False))]
base = None
for name, kq, vq in configs:
    lg = run(kq, vq)
    if base is None:
        base = lg
    agree = [int(lg[s].argmax() == ref[a.L0 + s].argmax()) for s in range(a.steps)]
    cs = [F.cosine_similarity(lg[s], ref[a.L0 + s], dim=0).item() for s in range(a.steps)]
    kl = [F.kl_div(F.log_softmax(lg[s], 0), F.log_softmax(ref[a.L0 + s], 0), log_target=True, reduction="sum").item() for s in range(a.steps)]
    cb = [F.cosine_similarity(lg[s], base[s], dim=0).item() for s in range(a.steps)]
    print("%-40s 对参考:argmax %.4f cos最小 %.4f KL均 %.5f KL最大 %.4f | 对基线 cos最小 %.4f cos<0.99 的步 %d"
          % (name, sum(agree) / len(agree), min(cs), sum(kl) / len(kl), max(kl), min(cb), sum(c < 0.99 for c in cb)), flush=True)
print("INT4_DIAG_DONE")
