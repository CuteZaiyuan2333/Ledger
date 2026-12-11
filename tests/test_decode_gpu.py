"""解码器对拍(需要 GPU):teacher forcing 下逐步 logits 对并行前向;逐步可见槽集合对定义;CUDA graph 重放对逐算子路径。"""
import argparse, json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import torch, torch.nn.functional as F

from pte import _accel
from pte.model import load_checkpoint
from pte.decode import Decoder
from pte.visibility import dense_reference

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", default="", help="缺省时用随机小模型(无外部数据也能跑)")
ap.add_argument("--tokens", default="", help="词元池 JSON;缺省时生成 Zipf 随机池")
ap.add_argument("--L0", type=int, default=1500); ap.add_argument("--steps", type=int, default=120)
a = ap.parse_args()
dev = _accel.DEV
if a.tokens and os.path.exists(a.tokens):
    pool = json.load(open(a.tokens))
else:                                                                    # 与默认检查点配套的随机池
    g = torch.Generator().manual_seed(0)
    if a.ckpt and os.path.exists(a.ckpt):
        pool = torch.multinomial(1.0 / torch.arange(1, 32001, dtype=torch.float64) ** 1.1, 32768,
                                 replacement=True, generator=g).tolist()
    else:
        pool = torch.randint(0, 512, (32768,), generator=g).tolist()
if a.ckpt and os.path.exists(a.ckpt):
    m, cfg = load_checkpoint(a.ckpt, dev, torch.bfloat16); m.eval()
else:
    from pte.model import PTEConfig, PTEModel
    torch.manual_seed(0)
    cfg = PTEConfig(vocab_size=512, d_model=256, n_layers=2, n_heads=4, n_kv_heads=2, head_dim=128,
                    d_ff=512, window=64)
    m = PTEModel(cfg).to(dev, torch.bfloat16).eval()
    print("未提供检查点,使用随机小模型(%s)" % _accel.describe())
rows = [pool[:a.L0], pool[5000:5000 + a.L0 - 200], pool[9000:9000 + 600]]      # 三行不同长度(含 t<W 的短行)
EXTRA = 60                                                                     # 续批阶段再走的步数
B = len(rows); Ltot = [len(r) + a.steps + EXTRA for r in rows]
full = [pool[:Ltot[0]], pool[5000:5000 + Ltot[1]], pool[9000:9000 + Ltot[2]]]
with torch.no_grad():
    ref = [m(torch.tensor([f], device=dev))[0].float() for f in full]         # 并行前向的逐位置 logits
dec = Decoder(m, B, Decoder.capacity(full, cfg.window))                     # 默认:CUDA graph
dec_e = Decoder(m, B, Decoder.capacity(full, cfg.window), graph=False)      # 逐算子对照
lg = dec.prefill(rows); lg_e = dec_e.prefill(rows)
assert torch.equal(lg, lg_e)
for b in range(B):
    agree = int(lg[b].argmax() == ref[b][len(rows[b]) - 1].argmax())
    cos = F.cosine_similarity(lg[b], ref[b][len(rows[b]) - 1], dim=0).item()
    print("prefill 行 %d 末位: argmax一致 %d cos %.6f" % (b, agree, cos))
    assert cos > 0.9999
vis_ref = [dense_reference(torch.tensor([f]), cfg.window)[0] for f in full]
gdiff = []; agree = [[] for _ in range(B)]; coss = [[] for _ in range(B)]; marg = [[] for _ in range(B)]; marg_bad = [[] for _ in range(B)]
for s in range(a.steps):
    toks = [full[b][len(rows[b]) + s] for b in range(B)]                    # teacher forcing
    t = list(dec.t)
    lg = dec.step(toks); lg_e = dec_e.step(toks)
    gdiff.append((lg - lg_e).abs().max().item())
    # 本步实际可见的槽内位置(begin 后、end 前的状态已在 step 内使用;这里用 end 后的 C(t) 校验)
    for b in range(B):
        want = vis_ref[b][t[b] + 1].nonzero().flatten().tolist()[:-1] if t[b] + 1 < len(full[b]) else None
        if want is not None:
            assert dec.fr.alive_positions(b) == want, ("C(t)", b, t[b])
        r = ref[b][t[b]]
        ok = int(lg[b].argmax() == r.argmax()); agree[b].append(ok)
        coss[b].append(F.cosine_similarity(lg[b], r, dim=0).item())
        t2 = r.topk(2).values; mg = (t2[0] - t2[1]).item(); marg[b].append(mg)
        if not ok: marg_bad[b].append(mg)
import statistics
for b in range(B):
    ag = sum(agree[b]) / len(agree[b])
    mb = statistics.median(marg_bad[b]) if marg_bad[b] else float("nan")
    print("行 %d(起点 %d,%d 步): argmax一致 %.4f  cos均值 %.6f  cos最小 %.6f | 不一致处参考 top1−top2 间距中位 %.4f  全体中位 %.4f"
          % (b, len(rows[b]), a.steps, ag, sum(coss[b]) / len(coss[b]), min(coss[b]), mb, statistics.median(marg[b])))
    # 判据:分歧只出现在近平票处(间距远小于全体中位),整体 cos 贴 1
    assert min(coss[b]) > 0.995 and ag > 0.9, (b, ag, min(coss[b]))
    if marg_bad[b]:
        assert mb < 0.5 * statistics.median(marg[b]), ("分歧不在近平票处", b, mb, statistics.median(marg[b]))
print("%s:%d 步 logits 最大绝对差 %.3e(逐位相同步数 %d/%d)" % (
    "graph 重放 vs 逐算子" if _accel.graph_available() else "逐算子两次运行(设备图不可用)",
    a.steps, max(gdiff), sum(1 for g in gdiff if g == 0.0), a.steps))
assert max(gdiff) < 1e-3, max(gdiff)
assert all(dec.fr.alive_positions(b) == dec_e.fr.alive_positions(b) for b in range(B))
# 续批:把行 1 换成新提示,其余行继续;新行按并行前向参考逐步对拍,老行不受影响
newp = pool[20000:20000 + 900]; newfull = pool[20000:20000 + 900 + EXTRA]
with torch.no_grad():
    ref_new = m(torch.tensor([newfull], device=dev))[0].float()
vis_new = dense_reference(torch.tensor([newfull]), cfg.window)[0]
lg1 = dec.replace_rows([1], [newp])
assert int(lg1[0].argmax() == ref_new[len(newp) - 1].argmax()) and dec.t[1] == len(newp)
rows2 = [full[0], newfull, full[2]]; ag2 = [[] for _ in range(B)]; cs2 = [[] for _ in range(B)]
for s in range(EXTRA):
    t = list(dec.t)
    toks = [rows2[b][t[b]] for b in range(B)]
    lg = dec.step(toks)
    for b in range(B):
        r = (ref_new if b == 1 else ref[b])[t[b]]
        ag2[b].append(int(lg[b].argmax() == r.argmax())); cs2[b].append(F.cosine_similarity(lg[b], r, dim=0).item())
    if t[1] + 1 < len(newfull):
        assert dec.fr.alive_positions(1) == vis_new[t[1] + 1].nonzero().flatten().tolist()[:-1], ("续批行 C(t)", t[1])
print("续批(行 1 换新提示后 %d 步):argmax一致 %s  cos最小 %s" % (EXTRA, [round(sum(x) / len(x), 3) for x in ag2], [round(min(x), 5) for x in cs2]))
assert all(min(x) > 0.995 and sum(x) / len(x) > 0.9 for x in cs2 for _ in [0]) and all(sum(x) / len(x) > 0.9 for x in ag2)
assert max(gdiff) < 1e-3, max(gdiff)
# 每步耗时(B=%d,继续 teacher forcing 64 步)
import statistics as _st
def _time(d, off):
    ms = []
    for s2 in range(64):
        toks = [full[b][min(len(rows[b]) + off + s2, len(full[b]) - 1)] for b in range(B)]
        e0, e1 = _accel.Event(enable_timing=True), _accel.Event(enable_timing=True)
        e0.record(); d.step(toks); e1.record(); _accel.synchronize(); ms.append(e0.elapsed_time(e1))
    return _st.median(ms[8:])
full = [pool[:Ltot[0] + 128], pool[5000:5000 + Ltot[1] + 128], pool[9000:9000 + Ltot[2] + 128]]
dec2 = Decoder(m, B, Decoder.capacity(full, cfg.window, 128)); dec2.prefill(rows)
dec2e = Decoder(m, B, Decoder.capacity(full, cfg.window), graph=False); dec2e.prefill(rows)
print("每步耗时中位(B=%d):%s %.2f ms   逐算子 %.2f ms" % (
    B, "graph" if _accel.graph_available() else "graph 请求已回退", _time(dec2, 0), _time(dec2e, 0)))
print("DECODE_PARITY_OK")
