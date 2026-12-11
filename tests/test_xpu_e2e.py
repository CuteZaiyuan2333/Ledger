"""端到端冒烟(需要 GPU:XPU 或 CUDA):不依赖外部检查点,随机小模型跑通整条链路。

1. 并行前反向:损失与全部梯度有限,优化器一步后损失下降。
2. 解码对拍:prefill + 逐步 teacher forcing 的 logits 对并行前向(cos > 0.999)。
3. int8 K/V 槽表解码:与 bf16 解码逐位接近(cos > 0.99)。
4. 分段形态(共享前缀 + 分支)前反向:梯度有限、形状正确。

用法:python tests/test_xpu_e2e.py  (PTE_DEVICE=xpu 或 cuda)
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import torch
import torch.nn.functional as F

from pte import _accel
from pte.decode import Decoder
from pte.model import PTEConfig, PTEModel

torch.manual_seed(0)
dev = _accel.DEV
CFG = PTEConfig(vocab_size=512, d_model=256, n_layers=2, n_heads=4, n_kv_heads=2, head_dim=128,
                d_ff=512, window=64)


def _model(dtype=torch.bfloat16):
    torch.manual_seed(0)
    return PTEModel(CFG).to(dev, dtype).eval()


def test_forward_backward_and_optimizer():
    m = _model()
    ids = torch.randint(0, CFG.vocab_size, (2, 192), device=dev)
    y = torch.randint(0, CFG.vocab_size, (2, 192), device=dev)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
    losses = []
    for _ in range(3):
        opt.zero_grad(set_to_none=True)
        logits = m(ids)
        loss = F.cross_entropy(logits.float().view(-1, CFG.vocab_size), y.view(-1))
        loss.backward()
        for p in m.parameters():
            if p.grad is not None:
                assert torch.isfinite(p.grad.float()).all(), "梯度出现非有限值"
        opt.step()
        losses.append(float(loss.detach()))
    assert losses[-1] < losses[0], losses
    print("  损失 %.3f → %.3f" % (losses[0], losses[-1]))


def test_decode_matches_parallel():
    m = _model()
    ids = torch.randint(0, CFG.vocab_size, (1, 220), device=dev)
    with torch.no_grad():
        ref = m(ids)[0].float()
    rows = [ids[0, :100].tolist()]
    dec = Decoder(m, 1, Decoder.capacity([ids[0].tolist()], CFG.window))
    with torch.no_grad():
        dec.prefill(rows)
        for step in range(120):
            lg = dec.step([ids[0, 100 + step].item()])[0]
            cos = F.cosine_similarity(lg, ref[100 + step], dim=0).item()
            assert cos > 0.999, (step, cos)
    print("  120 步解码 cos ≥ 0.999")


def test_decode_int8_kv():
    m = _model()
    ids = torch.randint(0, CFG.vocab_size, (1, 180), device=dev)
    rows = [ids[0, :80].tolist()]
    cap = Decoder.capacity([ids[0].tolist()], CFG.window)
    d16 = Decoder(m, 1, cap)
    d8 = Decoder(m, 1, cap, kv_int8=True)
    with torch.no_grad():
        a = d16.prefill(rows)
        b = d8.prefill(rows)
        assert F.cosine_similarity(a[0], b[0], dim=0).item() > 0.99
        for step in range(60):
            t = [ids[0, 80 + step].item()]
            a, b = d16.step(t), d8.step(t)
            cos = F.cosine_similarity(a[0], b[0], dim=0).item()
            assert cos > 0.99, (step, cos)
    print("  int8 槽表解码 cos > 0.99")


def test_split_attention():
    from pte.kernel import Index, attention_split
    from pte.visibility import expiry, nocc_x
    B, Lp, n = 2, 96, 48
    ids = torch.randint(0, 40, (B, Lp + n), device=dev)
    idx = Index(nocc_x(expiry(ids, 32)), cuda=False)
    H, Hkv, hd = 4, 2, 128
    q = torch.randn(B, n, H, hd, device=dev, dtype=torch.bfloat16, requires_grad=True)
    kp = torch.randn(1, Lp, Hkv, hd, device=dev, dtype=torch.bfloat16, requires_grad=True)
    vp = torch.randn(1, Lp, Hkv, hd, device=dev, dtype=torch.bfloat16, requires_grad=True)
    kb = torch.randn(B, n, Hkv, hd, device=dev, dtype=torch.bfloat16, requires_grad=True)
    vb = torch.randn(B, n, Hkv, hd, device=dev, dtype=torch.bfloat16, requires_grad=True)
    o = attention_split(q, kp, vp, kb, vb, hd ** -0.5, idx, Lp)
    assert o.shape == q.shape and torch.isfinite(o.float()).all()
    o.float().sum().backward()
    for t in (q, kp, vp, kb, vb):
        assert t.grad is not None and torch.isfinite(t.grad.float()).all()
    print("  分段注意力前反向 ok")


if __name__ == "__main__":
    print("设备:", _accel.describe())
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("ok", name, flush=True)
