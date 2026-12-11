"""注意力核的精确测试(需要 GPU)。

1. 可见集合恢复:L = D = 128,Q = 0(均匀权重),V 取位置独热 → 输出非零坐标即核实际读取的集合,
   与 visibility.dense_reference 逐位相等;词表小使大量 e(j) 落在 64 的整数倍上。
2. 前向对稠密 fp32 参考:真实规模(GQA),cos 与 argmax。
3. 反向对稠密 fp32 自动微分:dq/dk/dv 的 cos。
(与重构前旧核的逐位相等已在 2026-09-27 对拍通过,旧包删除后该项不再保留。)
"""
import os, sys, random
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import torch, torch.nn.functional as F

from pte import _accel
from pte import kernel
from pte.visibility import expiry, dense_reference

dev = _accel.DEV


def dense_attn(q, k, v, scale, vis):
    """稠密参考:q [B,L,H,hd] k/v [B,L,Hkv,hd] fp32,vis [B,L,L] bool。"""
    B, L, H, hd = q.shape; Hkv = k.shape[2]; rep = H // Hkv
    kk = k.repeat_interleave(rep, dim=2); vv = v.repeat_interleave(rep, dim=2)
    s = torch.einsum("blhd,bmhd->bhlm", q, kk) * scale
    s = s.masked_fill(~vis[:, None], float("-inf"))
    p = torch.softmax(s, -1)
    return torch.einsum("bhlm,bmhd->blhd", p, vv)


def test_visible_set_recovery():
    rng = random.Random(0)
    for trial in range(20):
        L = 128; V = rng.choice([2, 3, 5, 9]); W = rng.choice([0, 1, 5, 64, 100])
        ids = torch.randint(0, V, (1, L), device=dev)
        e = expiry(ids, W); idx = kernel.Index(e + 1)
        q = torch.zeros(1, L, 1, 128, device=dev, dtype=torch.bfloat16)
        k = torch.randn(1, L, 1, 128, device=dev, dtype=torch.bfloat16)
        v = torch.eye(128, device=dev, dtype=torch.bfloat16).view(1, L, 1, 128)
        o = kernel.attention(q, k, v, 1.0, idx)[0, :, 0].float()         # [L, 128]:行 i = 可见集合的均匀平均
        got = o > 1e-4
        want = dense_reference(ids, W)[0]
        assert torch.equal(got, want), (trial, V, W, (got != want).nonzero()[:5])
        # 数值也应精确:均匀权重下每个可见位置 1/|S|
        cnt = want.sum(1, keepdim=True).float()
        assert (o - want.float() / cnt).abs().max() < 2e-3


def test_forward_vs_dense():
    torch.manual_seed(0)
    for L, V, W in [(4096, 300, 512), (2048, 50, 1), (2049, 20, 0), (1000, 5000, 512)]:
        B, H, Hkv, hd = 2, 16, 8, 128
        ids = torch.randint(0, V, (B, L), device=dev)
        e = expiry(ids, W); idx = kernel.Index(e + 1)
        q = torch.randn(B, L, H, hd, device=dev, dtype=torch.bfloat16)
        k = torch.randn(B, L, Hkv, hd, device=dev, dtype=torch.bfloat16)
        v = torch.randn(B, L, Hkv, hd, device=dev, dtype=torch.bfloat16)
        o = kernel.attention(q, k, v, hd ** -0.5, idx).float()
        ref = dense_attn(q.float(), k.float(), v.float(), hd ** -0.5, dense_reference(ids, W))
        cos = F.cosine_similarity(o.flatten(0, 2), ref.flatten(0, 2), dim=-1)
        assert cos.min() > 0.995 and cos.mean() > 0.9999, (L, V, W, cos.min().item(), cos.mean().item())


def test_backward_vs_dense():
    torch.manual_seed(1)
    for L, V, W in [(2048, 200, 512), (1024, 7, 3)]:
        B, H, Hkv, hd = 1, 8, 4, 128
        ids = torch.randint(0, V, (B, L), device=dev)
        e = expiry(ids, W); idx = kernel.Index(e + 1)
        q = torch.randn(B, L, H, hd, device=dev, dtype=torch.bfloat16, requires_grad=True)
        k = torch.randn(B, L, Hkv, hd, device=dev, dtype=torch.bfloat16, requires_grad=True)
        v = torch.randn(B, L, Hkv, hd, device=dev, dtype=torch.bfloat16, requires_grad=True)
        do = torch.randn(B, L, H, hd, device=dev, dtype=torch.bfloat16)
        kernel.attention(q, k, v, hd ** -0.5, idx).backward(do)
        qf, kf, vf = [t.detach().float().requires_grad_(True) for t in (q, k, v)]
        dense_attn(qf, kf, vf, hd ** -0.5, dense_reference(ids, W)).backward(do.float())
        for a, b, n in [(q.grad, qf.grad, "dq"), (k.grad, kf.grad, "dk"), (v.grad, vf.grad, "dv")]:
            c = F.cosine_similarity(a.float().flatten(), b.flatten(), dim=0).item()
            assert c > 0.999, (L, V, W, n, c)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("ok", name, flush=True)
