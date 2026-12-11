"""逐层规则混入整层全注意力(layer_rules,如 pte*27,full*1)的对拍与计时(需要 GPU):
1. 分支前向(前缀共享 + 查询偏移)vs 整行前向:位置 ≥ qlo 的隐藏向量;
2. 共享前缀的分支 logp vs 解码器 teacher forcing(fp32 模型,注意力 bf16),混合规则下解码器走按位置只追加的全注意力层;
3. 解码器逐步 logits vs 整行前向(bf16,同一提示 + 续写);
4. 训练一步(前缀前向 + 分支前向 + 反向,LoRA 挂全部目标)纯 PTE vs 混合的耗时比。

    python tests/test_hybrid_gpu.py [--ckpt /home/lyy2/qwen3_0.6b_native.pt]
"""
import argparse, json, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import torch, torch.nn.functional as F

from pte import _accel
from pte.model import load_checkpoint, apply_lora, mark_only_lora_trainable, LORA_TARGETS_ALL
from pte.decode import Decoder
from pte.train import branch_logps, parse_rules

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", default="", help="缺省时用随机小模型(无外部数据也能跑)")
ap.add_argument("--tokens", default="")
ap.add_argument("--rules", default=None)
a = ap.parse_args()
dev = _accel.DEV
HAVE_CKPT = bool(a.ckpt and os.path.exists(a.ckpt))
rules = parse_rules(a.rules or ("pte*27,full*1" if HAVE_CKPT else "pte*3,full*1"))

if HAVE_CKPT:
    pool = json.load(open(a.tokens))
    m, cfg = load_checkpoint(a.ckpt, dev, torch.bfloat16, hidden_only=True, layer_rules=rules); m.eval()
    P = 3000                                                          # 远大于 W,PTE 层确有过期,全注意力层确实多看
    NBR, BRN, LORA_R, P4 = 8, 300, 256, 6000
else:
    from pte.model import PTEConfig, PTEModel
    torch.manual_seed(0)
    cfg = PTEConfig(vocab_size=512, d_model=256, n_layers=4, n_heads=4, n_kv_heads=2, head_dim=64,
                    d_ff=512, window=64, hidden_only=True, layer_rules=rules)
    m = PTEModel(cfg).to(dev, torch.bfloat16).eval()
    pool = torch.randint(0, cfg.vocab_size, (30000,), generator=torch.Generator().manual_seed(0)).tolist()
    P = 1000
    NBR, BRN, LORA_R, P4 = 4, 120, 64, 1500
    print("未提供检查点,使用随机小模型(%s),提示长度 %d" % (_accel.describe(), P))


def _new_model(rules_):
    if HAVE_CKPT:
        mm, _ = load_checkpoint(a.ckpt, dev, torch.bfloat16, hidden_only=True, layer_rules=rules_)
        return mm
    c = PTEConfig(**{**cfg.__dict__, "layer_rules": rules_})
    torch.manual_seed(0)
    return PTEModel(c).to(dev, torch.bfloat16)
prompt = pool[:P]; br = [pool[P:P + 40], pool[P:P + 25], pool[9000:9000 + 40]]

# ---- 1. 分支前向 vs 整行前向
with torch.no_grad():
    h_last, kvs = m.prefix_forward(torch.tensor([prompt], device=dev))
    nmax = 40
    rows = [prompt + g + [g[-1]] * (nmax - len(g)) for g in br]
    ids = torch.tensor(rows, device=dev)
    hb = m.branch_forward(kvs, ids, len(prompt))
    hf = m(ids, hidden_only=True)
    ref = hf[:, len(prompt):]
    cos = F.cosine_similarity(hb.float(), ref.float(), dim=-1)
    rel = ((hb.float() - ref.float()).abs().max() / ref.float().abs().max()).item()
    print("[1] 分支 vs 整行 hidden:cos最小 %.6f  相对最大差 %.3e" % (cos.min().item(), rel))
    assert cos.min() > 0.999 and rel < 2e-2

# ---- 2. 共享前缀 logp vs 解码器 teacher forcing(fp32)
m32 = m.float()
with torch.no_grad():
    lps = {}
    for sub, l in branch_logps(m32, prompt, br, dev, row_chunk=2):
        for j, x in zip(sub, l):
            lps[j] = x
    worst = 0.0
    for j, g in enumerate(br):
        dec = Decoder(m32, 1, Decoder.capacity([prompt], cfg.window, len(g)), max_pos=len(prompt) + len(g) + 8)
        assert any(dec.full) == ("full" in rules) and not (any(dec.full) and dec.fused)
        lg = dec.prefill([prompt])
        refl = [F.log_softmax(lg[0], -1)[g[0]].item()]
        for t in range(1, len(g)):
            lg = dec.step([g[t - 1]]); refl.append(F.log_softmax(lg[0], -1)[g[t]].item())
        worst = max(worst, (lps[j] - torch.tensor(refl, device=dev)).abs().max().item())
        del dec
    print("[2] 共享前缀 logp vs 解码器(fp32)最大差 %.3e(门限 1e-1)" % worst)
    assert worst < 1e-1
m = m32.bfloat16(); del m32

# ---- 3. 解码器(bf16,B=2,图与逐算子)vs 整行前向
with torch.no_grad():
    cont = [pool[P:P + 48], pool[20000:20000 + 48]]
    prompts = [pool[:P], pool[12000:12000 + 2500]]
    full_rows = [p + c for p, c in zip(prompts, cont)]
    for graph in (True, False):
        dec = Decoder(m, 2, Decoder.capacity(prompts, cfg.window, 48), max_pos=max(len(r) for r in full_rows) + 8, graph=graph)
        lg = [dec.prefill(prompts)]
        for t in range(47):
            lg.append(dec.step([cont[0][t], cont[1][t]]))
        lg = torch.stack(lg, 1)                                          # [2, 48, V]
        agree, cmin = [], []
        for b in range(2):
            L = len(full_rows[b]); h = m(torch.tensor([full_rows[b]], device=dev), hidden_only=True)[0]
            ref = F.linear(h[len(prompts[b]) - 1:L - 1], m.out_weight()).float()
            agree.append((lg[b].argmax(-1) == ref.argmax(-1)).float().mean().item())
            cmin.append(F.cosine_similarity(lg[b], ref, dim=-1).min().item())
        print("[3] 解码器(%s) vs 整行前向:argmax 一致 %s  cos最小 %s" % (
              "graph" if graph and _accel.graph_available() else "eager",
              [round(x, 3) for x in agree], [round(x, 5) for x in cmin]))
        assert min(cmin) > 0.995 and min(agree) > 0.9
        del dec

# ---- 4. 训练一步耗时:纯 PTE vs 混合(同一份权重,LoRA 全部目标 r256)
def step_time(rules_):
    mm = _new_model(rules_)
    apply_lora(mm, LORA_TARGETS_ALL, LORA_R); mark_only_lora_trainable(mm); mm.train()
    pr = pool[:P4]; brs = [pool[P4 + 400 * i:P4 + 400 * i + BRN] for i in range(NBR)]
    def one():
        tot = None
        for sub, l in branch_logps(mm, pr, brs, dev, row_chunk=4):
            for x in l:
                tot = -x.sum() if tot is None else tot - x.sum()
        tot.backward()
        mm.zero_grad(set_to_none=True)
    for _ in range(3):
        one()
    _accel.synchronize(); t0 = time.time()
    for _ in range(10):
        one()
    _accel.synchronize()
    del mm; _accel.empty_cache()
    return (time.time() - t0) / 10
tp, th = step_time(None), step_time(rules)
print("[4] 训练一步(前缀 %d + %d 分支 × %d):纯 PTE %.1f ms  混合 %.1f ms  比值 %.3f" % (P4, NBR, BRN, tp * 1e3, th * 1e3, th / tp))
print("HYBRID_TEST_PASS")
