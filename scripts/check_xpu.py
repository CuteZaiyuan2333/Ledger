"""XPU 环境自检:设备、Triton 驱动编译、Ledger 前反向。

    source scripts/xpu_env.sh
    python scripts/check_xpu.py

失败时会打印具体是哪一层(设备 / Triton 编译 / 核数值),便于定位:
  - "spirv_utils" 编译失败  → CPATH 没指向 level_zero/ze_api.h
  - "ast.Num"               → Python 3.14 + Triton 3.5,pte 包在被 import 时会打补丁
"""
import os
import sys
import traceback

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import torch

ok = True


def step(name, fn):
    global ok
    try:
        info = fn()
        print("[ok] %-28s %s" % (name, info or ""))
    except Exception as ex:                                    # noqa: BLE001
        ok = False
        print("[FAIL] %-26s %s: %s" % (name, type(ex).__name__, str(ex).splitlines()[0][:300]))
        if os.environ.get("PTE_DEBUG"):
            traceback.print_exc()


def dev_info():
    from pte import _accel
    return _accel.describe()


def triton_kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def add(x, y, o, n):
        i = tl.program_id(0) * 256 + tl.arange(0, 256)
        m = i < n
        tl.store(o + i, tl.load(x + i, mask=m) + tl.load(y + i, mask=m), mask=m)

    x = torch.arange(1024, device="xpu", dtype=torch.float32)
    o = torch.empty_like(x)
    add[(4,)](x, x, o, 1024)
    torch.xpu.synchronize()
    assert torch.equal(o, 2 * x)
    return "triton %s" % triton.__version__


def ledger_kernel():
    from pte.kernel import Index, attention
    from pte.visibility import expiry
    L, H, Hkv, hd = 1024, 4, 2, 128
    ids = torch.randint(0, 128, (1, L), device="xpu")
    idx = Index(expiry(ids, 128) + 1)
    q = torch.randn(1, L, H, hd, device="xpu", dtype=torch.bfloat16, requires_grad=True)
    k = torch.randn(1, L, Hkv, hd, device="xpu", dtype=torch.bfloat16, requires_grad=True)
    v = torch.randn(1, L, Hkv, hd, device="xpu", dtype=torch.bfloat16, requires_grad=True)
    o = attention(q, k, v, hd ** -0.5, idx)
    o.float().square().mean().backward()
    torch.xpu.synchronize()
    assert all(t.grad is not None and torch.isfinite(t.grad.float()).all() for t in (q, k, v))
    return "fwd+bwd finite"


def model_step():
    from pte.model import PTEConfig, PTEModel
    cfg = PTEConfig(vocab_size=256, d_model=256, n_layers=1, n_heads=2, n_kv_heads=1, head_dim=128,
                    d_ff=256, window=64)
    m = PTEModel(cfg).to("xpu", torch.bfloat16)
    ids = torch.randint(0, 256, (1, 128), device="xpu")
    loss = m(ids).float().square().mean()
    loss.backward()
    return "loss %.3f" % float(loss.detach())


if __name__ == "__main__":
    if not torch.xpu.is_available():
        print("[FAIL] torch.xpu 不可用:需要 torch 的 XPU 构建,且 XPU 驱动可见。")
        sys.exit(1)
    step("设备", dev_info)
    step("Triton 编译", triton_kernel)
    step("Ledger 注意力核", ledger_kernel)
    step("PTE 模型单步", model_step)
    sys.exit(0 if ok else 1)
