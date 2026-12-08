"""B=1 解码的八种配置对拍(需要 A100):逐算子 / 逐层融合核 / 持久核 × bf16 / int8 KV,持久核另有 int8 权重(W8)两臂。
每种都在 teacher forcing 下逐步对并行前向参考比 argmax 与 cos,并与逐算子 bf16 基线互比;报告每步耗时(CUDA graph)。"""
import argparse, json, os, statistics, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import torch, torch.nn.functional as F
from pte.model import load_checkpoint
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
results = {}
ARMS = (("逐算子 bf16", dict(fused=False)), ("融合核 bf16", dict(fused=True, persistent=False)),
        ("逐算子 int8", dict(fused=False, kv_int8=True)), ("融合核 int8", dict(fused=True, persistent=False, kv_int8=True)),
        ("融合核 W8", dict(fused=True, persistent=False, w_int8=True)), ("融合核 W8+int8KV", dict(fused=True, persistent=False, w_int8=True, kv_int8=True)),
        ("持久核 bf16", dict(fused=True, persistent=True)), ("持久核 int8KV", dict(fused=True, persistent=True, kv_int8=True)),
        ("持久核 W8", dict(fused=True, persistent=True, w_int8=True)), ("持久核 W8+int8KV", dict(fused=True, persistent=True, w_int8=True, kv_int8=True)))
for name, kw in ARMS:
    dec = Decoder(m, 1, Decoder.capacity([full], cfg.window), **kw)
    lg0 = dec.prefill([prompt])
    outs = []
    for s in range(a.steps):
        t = dec.t[0]
        outs.append(dec.step([full[t]])[0].clone())
    torch.cuda.synchronize()
    ms = []
    for s in range(64):
        t = dec.t[0]
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record(); dec.step([full[t]]); e1.record(); torch.cuda.synchronize(); ms.append(e0.elapsed_time(e1))
    results[name] = (torch.stack(outs), statistics.median(ms[8:]))
    del dec; torch.cuda.empty_cache()
base = results["逐算子 bf16"][0]
for name, (lg, ms) in results.items():
    agree = [int(lg[s].argmax() == ref[a.L0 + s].argmax()) for s in range(a.steps)]
    cs = [F.cosine_similarity(lg[s], ref[a.L0 + s], dim=0).item() for s in range(a.steps)]
    ab = [int(lg[s].argmax() == base[s].argmax()) for s in range(a.steps)]
    cb = [F.cosine_similarity(lg[s], base[s], dim=0).item() for s in range(a.steps)]
    kl = [F.kl_div(F.log_softmax(lg[s], 0), F.log_softmax(ref[a.L0 + s], 0), log_target=True, reduction="sum").item() for s in range(a.steps)]
    print("%-10s 每步 %.2f ms | 对参考:argmax一致 %.4f cos均值 %.6f cos最小 %.6f KL均值 %.5f 最大 %.4f | 对逐算子bf16:argmax一致 %.4f cos最小 %.6f"
          % (name, ms, sum(agree) / len(agree), sum(cs) / len(cs), min(cs), sum(kl) / len(kl), max(kl), sum(ab) / len(ab), min(cb)), flush=True)
    if "int8" not in name and "W8" not in name:
        assert sum(agree) / len(agree) > 0.9 and min(cs) > 0.995, name      # 对参考的判据与 test_decode_gpu 相同
        assert min(cb) > 0.999, name                                           # 与逐算子 bf16 只差取整顺序
    else:
        # int8(K 通道平滑 + 逐行 absmax)的容限:argmax 一致率是近平票位的翻转计数,n=120 下逐次抖动 ±0.03,只设 0.85 的地板;
        # 主判据是分布距离:cos 最小 > 0.99、逐步 KL(参考‖int8)均值 < 0.02(坏的量化——无平滑的逐行 int8——cos 最小 0.88)
        assert sum(agree) / len(agree) >= 0.85 and min(cs) > 0.99 and sum(kl) / len(kl) < 0.02, name
print("DECODE_FUSED_OK")
