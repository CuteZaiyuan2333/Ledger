"""指数衰减(decay_hl)路径对拍:Triton 前向 / 反向 对稠密 fp32 参考,以及模型层面 rope=False + decay_hl 前向可跑。

    python tests/test_decay_gpu.py
"""
import math
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch

from pte import _accel
import torch.nn.functional as F

from pte import kernel
from pte.visibility import expiry


def cos_(a, b):
    return float(F.cosine_similarity(a.flatten().float(), b.flatten().float(), dim=0))


def main():
    torch.manual_seed(0); dev = _accel.DEV
    B, L, H, hd = 2, 2048, 4, 128
    ids = torch.randint(0, 500, (B, L), device=dev)
    e = expiry(ids, 256)
    idx = kernel.Index(e + 1, None, cuda=False)
    hl = torch.tensor([8192.0, 2048.0, 512.0, 128.0], device=dev)
    slope = -1.0 / hl
    q = torch.randn(B, L, H, hd, device=dev, dtype=torch.bfloat16, requires_grad=True)
    k = torch.randn_like(q, requires_grad=True); v = torch.randn_like(q, requires_grad=True)
    do = torch.randn(B, L, H, hd, device=dev)
    o = kernel.attention(q, k, v, hd ** -0.5, idx, slope=slope)
    o.float().mul(do).sum().backward()
    g = [x.grad.clone() for x in (q, k, v)]
    qf, kf, vf = [x.detach().float().requires_grad_(True) for x in (q, k, v)]
    pos = torch.arange(L, device=dev)
    vis = (pos[None, None, :] <= pos[None, :, None]) & (e[:, None, :] >= pos[None, :, None])            # [B, i, j]
    bias = slope[None, :, None, None] * math.log(2) * (pos[:, None] - pos[None, :]).float()[None, None]  # [1, H, i, j]
    s = torch.einsum("bihd,bjhd->bhij", qf, kf) * hd ** -0.5 + bias
    p = s.masked_fill(~vis[:, None], float("-inf")).softmax(-1)
    o2 = torch.einsum("bhij,bjhd->bihd", p, vf)
    (o2 * do).sum().backward()
    c = [cos_(o, o2)] + [cos_(a, b.grad) for a, b in zip(g, (qf, kf, vf))]
    print("decay fwd cos %.6f | dq %.6f dk %.6f dv %.6f" % tuple(c))
    assert min(c) > 0.999, c
    # 关掉衰减时与原路径一致(同 Triton 块表)
    o0 = kernel.attention(q.detach(), k.detach(), v.detach(), hd ** -0.5, idx)
    o0z = kernel.attention(q.detach(), k.detach(), v.detach(), hd ** -0.5, idx, slope=torch.zeros(H, device=dev))
    print("slope=0 vs 无衰减 max|diff| %.3e" % float((o0.float() - o0z.float()).abs().max()))
    assert torch.equal(o0, o0z)
    # 模型层面
    from pte.model import PTEConfig, PTEModel
    cfg = PTEConfig(vocab_size=1000, d_model=256, n_layers=2, n_heads=4, n_kv_heads=4, head_dim=128, d_ff=512,
                    window=256, rope=False, decay_hl=(8192, 2048, 512, 128), hidden_only=True)
    m = PTEModel(cfg).to(dev, torch.bfloat16)
    h = m(ids)
    h.float().mean().backward()
    print("model rope=False+decay forward/backward ok", tuple(h.shape), "buffer", m.layers[0].decay_slope.tolist())
    print("DECAY_TEST_PASS")


if __name__ == "__main__":
    main()
