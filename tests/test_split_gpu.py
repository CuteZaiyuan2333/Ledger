"""分段注意力(共享前缀 K/V 不按行复制)与拼接后的普通注意力,各自对 fp32 稠密参照:输出与 q/前缀 K/V/分支 K/V 的梯度逐项对拍(需要 GPU)。
分段形态的误差不得超过拼接形态的 2 倍(+2e-3)。
覆盖 pte 规则(类型最近位置 ∪ 窗口)与 full 规则(nocc_x ≡ L);前缀长度不是块大小整数倍。

    python tests/test_split_gpu.py
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import torch

from pte import _accel
from pte import kernel
from pte.visibility import expiry

torch.manual_seed(0)
dev = _accel.DEV
H, Hkv, D = 16, 8, 128
for rule, qlo, n, G in (("pte", 3001, 300, 4), ("full", 3001, 300, 4), ("pte", 777, 129, 3), ("pte", 9000, 64, 6)):
    L = qlo + n
    pre = torch.randint(0, 500, (1, qlo), device=dev)
    ids = torch.cat([pre.expand(G, qlo), torch.randint(0, 500, (G, n), device=dev)], 1)
    if rule == "full":
        nx = torch.full((G, L), L, dtype=torch.int32, device=dev)
    else:
        nx = expiry(ids, 512) + 1
    index = kernel.Index(nx, None, cuda=False)
    q = torch.randn(G, n, H, D, device=dev, dtype=torch.bfloat16, requires_grad=True)
    kp = torch.randn(1, qlo, Hkv, D, device=dev, dtype=torch.bfloat16, requires_grad=True)
    vp = torch.randn(1, qlo, Hkv, D, device=dev, dtype=torch.bfloat16, requires_grad=True)
    kb = torch.randn(G, n, Hkv, D, device=dev, dtype=torch.bfloat16, requires_grad=True)
    vb = torch.randn(G, n, Hkv, D, device=dev, dtype=torch.bfloat16, requires_grad=True)
    go = torch.randn(G, n, H, D, device=dev, dtype=torch.bfloat16)
    o1 = kernel.attention_split(q, kp, vp, kb, vb, D ** -0.5, index, qlo)
    g1 = torch.autograd.grad(o1, (q, kp, vp, kb, vb), go)
    K = torch.cat([kp.expand(G, -1, -1, -1), kb], 1); V = torch.cat([vp.expand(G, -1, -1, -1), vb], 1)
    o2 = kernel.attention(q, K, V, D ** -0.5, index, qlo)
    g2 = torch.autograd.grad(o2, (q, kp, vp, kb, vb), go)
    # fp32 稠密参照:keep[i, j] = j ≤ i ≤ e(j)(nocc_x = e + 1),查询位置 qlo..L−1
    leaves = [x.detach().float().requires_grad_(True) for x in (q, kp, vp, kb, vb)]
    qf, kpf, vpf, kbf, vbf = leaves
    Kf = torch.cat([kpf.expand(G, -1, -1, -1), kbf], 1).repeat_interleave(H // Hkv, 2)
    Vf = torch.cat([vpf.expand(G, -1, -1, -1), vbf], 1).repeat_interleave(H // Hkv, 2)
    i = torch.arange(qlo, L, device=dev)[:, None]; j = torch.arange(L, device=dev)[None]
    keep = (j <= i)[None] & (i[None] < nx[:, None, :].long())                       # [G, n, L]
    sc = torch.einsum("bihd,bjhd->bhij", qf, Kf) * D ** -0.5
    o3 = torch.einsum("bhij,bjhd->bihd", sc.masked_fill(~keep[:, None], float("-inf")).softmax(-1), Vf)
    g3 = torch.autograd.grad(o3, leaves, go.float())
    def rel(a, b):
        return ((a.float() - b.float()).abs().max() / b.float().abs().max().clamp(min=1e-6)).item()
    r1 = [rel(o1, o3)] + [rel(a, b) for a, b in zip(g1, g3)]
    r2 = [rel(o2, o3)] + [rel(a, b) for a, b in zip(g2, g3)]
    names = ("o", "dq", "dkp", "dvp", "dkb", "dvb")
    print("%-4s qlo=%5d n=%3d G=%d  对 fp32 参照 相对最大差(分段 / 拼接):%s" % (rule, qlo, n, G,
          "  ".join("%s %.1e/%.1e" % (nm, x, y) for nm, x, y in zip(names, r1, r2))))
    assert max(r1) < 2e-2 and all(x <= 2 * y + 2e-3 for x, y in zip(r1, r2)), (r1, r2)
print("SPLIT_TEST_PASS")
