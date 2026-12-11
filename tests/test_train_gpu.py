"""训练入口的对拍与冒烟(需要 GPU):
1. 分支前向(前缀共享 + 查询偏移)与整行前向在位置 ≥ qlo 上逐位相等;
2. 共享前缀的分支 logp 与解码器 teacher forcing 的 logp 一致(fp32 模型,注意力 bf16);
3. 梯度经共享前缀回传(LoRA);
4. 三种模式各跑几步(合成数据),检查点/适配器落盘。"""
import argparse, json, os, subprocess, sys, tempfile
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np, torch, torch.nn.functional as F
from pte import _accel
from pte.model import load_checkpoint, apply_lora, mark_only_lora_trainable
from pte.decode import Decoder
from pte.train import branch_logps

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", default="", help="缺省时用随机小模型;跳过需要真实检查点/分词器的 sft、grpo")
ap.add_argument("--tokens", default="")
ap.add_argument("--tokenizer", default="")
a = ap.parse_args()
dev = _accel.DEV; PY = sys.executable; ROOT = os.path.join(os.path.dirname(__file__), "..")
HAVE_CKPT = bool(a.ckpt and os.path.exists(a.ckpt))
if HAVE_CKPT:
    pool = json.load(open(a.tokens))
else:
    from pte.model import PTEConfig, PTEModel
    torch.manual_seed(0)
    cfg = PTEConfig(vocab_size=512, d_model=256, n_layers=2, n_heads=4, n_kv_heads=2, head_dim=64,
                    d_ff=512, window=32, hidden_only=True)
    m = PTEModel(cfg).to(dev, torch.bfloat16).eval()
    pool = torch.randint(0, cfg.vocab_size, (60000,), generator=torch.Generator().manual_seed(0)).tolist()
    print("未提供检查点,使用随机小模型(%s)" % _accel.describe())

# ---- 1. 分支前向 vs 整行前向
if HAVE_CKPT:
    m, cfg = load_checkpoint(a.ckpt, dev, torch.bfloat16, hidden_only=True); m.eval()
prompt = pool[:777]; br = [pool[777:777 + 40], pool[777:777 + 25], pool[3000:3000 + 40]]
with torch.no_grad():
    h_last, kvs = m.prefix_forward(torch.tensor([prompt], device=dev))
    nmax = 40
    rows = [prompt + g + [g[-1]] * (nmax - len(g)) for g in br]
    ids = torch.tensor(rows, device=dev)
    hb = m.branch_forward(kvs, ids, len(prompt))                      # [3, 40, D]
    hf = m(ids, hidden_only=True)                                     # [3, 817, D]
    ref = hf[:, len(prompt):]
    # 不同 GEMM 形状(M=3×817 与 1×777)选到不同 cuBLAS 核,不能要求逐位相等;判据:逐位置余弦与相对差
    cos = F.cosine_similarity(hb.float(), ref.float(), dim=-1)
    rel = ((hb.float() - ref.float()).abs().max() / ref.float().abs().max()).item()
    print("分支 vs 整行 hidden:cos最小 %.6f  相对最大差 %.3e" % (cos.min().item(), rel))
    assert cos.min() > 0.999 and rel < 2e-2
    hl = hf[0, len(prompt) - 1].float()
    assert F.cosine_similarity(h_last[0].float(), hl, dim=0) > 0.999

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
        lg = dec.prefill([prompt])
        ref = [F.log_softmax(lg[0], -1)[g[0]].item()]
        for t in range(1, len(g)):
            lg = dec.step([g[t - 1]]); ref.append(F.log_softmax(lg[0], -1)[g[t]].item())
        d = (lps[j] - torch.tensor(ref, device=dev)).abs().max().item(); worst = max(worst, d)
        del dec
    print("共享前缀 logp vs 解码器(fp32)最大差 %.3e(门限 1e-1)" % worst)
    assert worst < 1e-1
m = m32.bfloat16(); del m32

# ---- 3. 梯度经共享前缀回传
apply_lora(m, "q,k,v,o", 8); mark_only_lora_trainable(m); m.train()
loss = None
for ci, (sub, l) in enumerate(branch_logps(m, prompt, br, dev, row_chunk=2)):
    part = sum(-x.sum() for x in l)
    part.backward(retain_graph=(ci < 1))
gnorm = sum(float(p.grad.float().norm()) for p in m.parameters() if p.requires_grad and p.grad is not None)
nz = sum(1 for p in m.parameters() if p.requires_grad and p.grad is not None and float(p.grad.abs().sum()) > 0)
print("LoRA 梯度:范数和 %.3g  非零张量 %d" % (gnorm, nz))
assert gnorm > 0 and nz > 0 and torch.isfinite(torch.tensor(gnorm))
del m; _accel.empty_cache()

# ---- 4. 三种模式冒烟(合成数据)
tmp = tempfile.mkdtemp(prefix="pte_smoke_")
env = dict(os.environ, PYTHONPATH=ROOT, CUDA_VISIBLE_DEVICES=os.environ.get("CUDA_VISIBLE_DEVICES", "0"))
def run(args):
    r = subprocess.run([PY, "-m", "pte.train"] + args, cwd=ROOT, env=env, capture_output=True, text=True)
    tail = "\n".join((r.stdout + r.stderr).strip().splitlines()[-12:])
    print("$ pte.train " + " ".join(args[:2]) + "\n" + tail)
    assert r.returncode == 0, "退出码 %d" % r.returncode
    return r.stdout
# pretrain:合成语料(词表 512,20 篇)+ 小模型
d = os.path.join(tmp, "data"); os.makedirs(d)
rng = np.random.default_rng(0)
docs = [rng.integers(0, 512, size=int(rng.integers(300, 900))) for _ in range(20)]
np.concatenate(docs).astype(np.int32).tofile(os.path.join(d, "tokens.bin"))
np.concatenate([[0], np.cumsum([len(x) for x in docs])]).astype(np.int64).tofile(os.path.join(d, "doc_offsets.bin"))
json.dump(dict(vocab_size=512, total_tokens=int(sum(len(x) for x in docs))), open(os.path.join(d, "meta.json"), "w"))
out = run(["pretrain", "--data", d, "--out", os.path.join(tmp, "pt"), "--seq_len", "256", "--batch", "2", "--accum", "2",
           "--steps", "4", "--log_every", "1", "--warmup", "1", "--doc_isolate", "1",
           "--arch", "vocab_size=512,d_model=128,n_layers=2,n_heads=4,n_kv_heads=2,head_dim=32,d_ff=256,window=8"])
assert os.path.exists(os.path.join(tmp, "pt", "final.pt"))
# sft/grpo:需要真实检查点与分词器;无外部数据时只跑 pretrain
if not HAVE_CKPT:
    print("跳过 sft/grpo(未提供 --ckpt);pretrain 已通过")
    print("TRAIN_SMOKE_OK")
    raise SystemExit(0)
# sft:0.6B + LoRA,PG-19 词元合成 3 组
gp = os.path.join(tmp, "groups.jsonl")
with open(gp, "w") as f:
    for i in range(3):
        base = 20000 + i * 3000
        p = pool[base:base + 500]; bs = [pool[base + 500:base + 540], pool[base + 600:base + 630]]
        f.write(json.dumps(dict(p=p, b=bs, s=[10, 8])) + "\n")
out = run(["sft", "--ckpt", a.ckpt, "--groups", gp, "--out", os.path.join(tmp, "sft"), "--lora_r", "8",
           "--sup_budget", "40", "--steps", "2", "--log_every", "1", "--warmup", "1", "--row_chunk", "2"])
assert os.path.exists(os.path.join(tmp, "sft", "final.adapter.pt"))
# grpo:0.6B + LoRA,合成题池(参考答案取自续写文本)
from transformers import AutoTokenizer
from pte.data.pool import save_pool
tk = AutoTokenizer.from_pretrained(a.tokenizer)
prompts, golds = [], []
for i in range(3):
    base = 40000 + i * 2000
    prompts.append(pool[base:base + 400]); golds.append(["and", "of", "in"][i])
pp = os.path.join(tmp, "pool.npz"); save_pool(pp, prompts, golds)
out = run(["grpo", "--ckpt", a.ckpt, "--pool", pp, "--tokenizer", a.tokenizer, "--out", os.path.join(tmp, "grpo"),
           "--lora_r", "8", "--iters", "2", "--pbatch", "2", "--group", "6", "--max_new", "16", "--reward2", "0",
           "--vmin", "0.0", "--log_every", "1", "--row_chunk", "3"])
assert os.path.exists(os.path.join(tmp, "grpo", "last.adapter.pt"))
recs = [json.loads(l) for l in open(os.path.join(tmp, "grpo", "grpo_log.jsonl"))]
print("grpo 记录:", recs)
assert len(recs) == 2
print("TRAIN_SMOKE_OK")
