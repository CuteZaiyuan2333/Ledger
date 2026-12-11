"""预训练、SFT 与 GRPO 入口；全位置蒸馏见 pte.distill。

    python -m pte.train pretrain --data DIR --out DIR --seq_len 32768 --batch 1 --accum 8 --steps N \\
        --arch vocab_size=32000,d_model=1024,n_layers=28,n_heads=16,n_kv_heads=16,head_dim=128,d_ff=3072
    python -m pte.train sft   --ckpt base.pt --groups g.jsonl --out DIR --lora_r 256 [--adapter a.pt]
    python -m pte.train grpo  --ckpt base.pt --adapter a.pt --pool p.npz --out DIR

多卡:torchrun --nproc_per_node=N -m pte.train <mode> ...。三种模式共用模型构建、优化器
(bf16 前向 + fp32 主权重)、损失与检查点;监督训练与强化训练共用前缀共享的分支前向
(提示带梯度前向一次,各分支挂共享 K/V),强化训练的采样走 decode.Decoder。
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import time

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from . import _accel
from .decode import Decoder
from .model import (LORA_TARGETS_ALL, PTEConfig, PTEModel, apply_lora, load_checkpoint, load_lora_state_dict,
                    lora_state_dict, mark_only_lora_trainable, save_checkpoint)


# ------------------------------------------------------------------------------------- 公共
def dist_init():
    if "RANK" in os.environ:
        local = int(os.environ["LOCAL_RANK"]); _accel.set_device(local)
        dist.init_process_group({"cuda": "nccl", "xpu": "ccl"}.get(_accel.backend(), "gloo"))
        return dist.get_rank(), dist.get_world_size(), local
    return 0, 1, 0


class Log:
    def __init__(self, out: str | None, rank: int):
        self.f = open(os.path.join(out, "train.log"), "a") if (out and rank == 0) else None
        self.rank = rank

    def __call__(self, msg: str):
        if self.rank == 0:
            print(msg, flush=True)
            if self.f:
                self.f.write(time.strftime("%H:%M:%S ") + msg + "\n"); self.f.flush()


def lr_at(step: int, total: int, warmup: int, lr: float, min_lr: float) -> float:
    if step < warmup:
        return lr * step / max(1, warmup)                       # 与旧 pretrain 线一致:首步 lr=0
    t = (step - warmup) / max(1, total - warmup)
    return min_lr + 0.5 * (lr - min_lr) * (1 + math.cos(math.pi * min(1.0, t)))


class Optim:
    """bf16 前向参数 + fp32 主权重的 AdamW;step 时跨 rank 求平均梯度、裁剪、更新并写回 bf16。"""

    def __init__(self, params, lr: float, weight_decay: float, world: int):
        self.p = list(params); self.world = world
        self.master = [p.detach().clone().float().requires_grad_(True) for p in self.p]
        self.opt = torch.optim.AdamW(self.master, lr=lr, weight_decay=weight_decay, betas=(0.9, 0.95), fused=True)

    def step(self, lr: float, clip: float) -> float:
        gs = [torch.zeros_like(m) if p.grad is None else p.grad.float() for p, m in zip(self.p, self.master)]
        if self.world > 1:                                         # 拼成一块只做一次跨卡求和(逐参数求和时 LoRA 每步要 224 次)
            flat = torch.cat([g.reshape(-1) for g in gs]); dist.all_reduce(flat); flat /= self.world
            gs = list(torch.split(flat, [g.numel() for g in gs]))
        for p, m, g in zip(self.p, self.master, gs):
            m.grad = g.view_as(m); p.grad = None
        gn = torch.nn.utils.clip_grad_norm_(self.master, clip, error_if_nonfinite=True)
        for g in self.opt.param_groups:
            g["lr"] = lr
        self.opt.step(); self.opt.zero_grad(set_to_none=True)
        with torch.no_grad():
            torch._foreach_copy_([p.data for p in self.p], [m.data.to(p.dtype) for p, m in zip(self.p, self.master)])
        return float(gn)

    def state_dict(self):
        return dict(opt=self.opt.state_dict(), master=[m.detach().cpu() for m in self.master])

    def load_state_dict(self, sd):
        self.opt.load_state_dict(sd["opt"])
        with torch.no_grad():
            for m, x in zip(self.master, sd["master"]):
                m.copy_(x.to(m.device))
            for p, m in zip(self.p, self.master):
                p.copy_(m.to(p.dtype))


def parse_arch(spec: str) -> dict:
    out = {}
    for kv in spec.split(","):
        k, v = kv.split("=")
        out[k.strip()] = (v.strip().lower() == "true") if v.strip().lower() in ("true", "false") else (
            float(v) if "." in v or "e" in v.lower() and k.strip() in ("rope_base", "rms_eps") else int(v))
    return out


def parse_rules(spec: str) -> tuple:
    """"pte*27,full*1" → ("pte",)*27 + ("full",)。"""
    out = []
    for part in spec.split(","):
        r, _, k = part.partition("*")
        out += [r.strip()] * (int(k) if k else 1)
    return tuple(out)


def build_model(a, dev, hidden_only: bool = True):
    """检查点(PTE 或旧原生)或 --arch 新建;可选 LoRA。返回 (model, cfg, 可训参数)。"""
    ov = dict(hidden_only=hidden_only, grad_ckpt=bool(a.grad_ckpt))
    for k in ("window", "attention", "sink", "win_only", "doc_isolate"):
        v = getattr(a, k, None)
        if v is not None:
            ov[k] = v
    if getattr(a, "layer_rules", None):
        ov["layer_rules"] = parse_rules(a.layer_rules)
    if a.ckpt:
        model, cfg = load_checkpoint(a.ckpt, dev, torch.bfloat16, **ov)
    else:
        assert a.arch, "无 --ckpt 时必须给 --arch"
        cfg = PTEConfig(**parse_arch(a.arch), **ov)
        model = PTEModel(cfg).to(dev, torch.bfloat16)
    if a.adapter:                                                     # 续训:秩与目标层由适配器决定
        ad = torch.load(a.adapter, map_location=dev, weights_only=False)
        load_lora_state_dict(model, ad.get("state_dict", ad))
        mark_only_lora_trainable(model)
    elif a.lora_r:
        apply_lora(model, a.lora_targets, a.lora_r)
        mark_only_lora_trainable(model)
    trainable = [p for p in model.parameters() if p.requires_grad]
    # Fresh models/adapters use rank-local RNGs; synchronize before creating
    # FP32 optimizer masters so every rank optimizes the same parameters.
    if dist.is_initialized():
        for p in model.parameters():
            dist.broadcast(p.data, src=0)
        for b in model.buffers():
            dist.broadcast(b, src=0)
    return model, cfg, trainable


def save_adapter(model, path, **meta):
    torch.save(dict(lora=meta, state_dict=lora_state_dict(model)), path)


def masked_ce(hidden: torch.Tensor, out_w: torch.Tensor, targets: torch.Tensor, mask: torch.Tensor,
              chunk: int = 4096) -> tuple[torch.Tensor, torch.Tensor]:
    """分块交叉熵(输出头逐块施加并重算,不物化整张 logits)。返回 (ce 之和, 有效位置数)。"""
    H = hidden.reshape(-1, hidden.shape[-1]); tg = targets.reshape(-1); mk = mask.reshape(-1)

    def blk(h, t, m):
        return (F.cross_entropy(F.linear(h, out_w).float(), t, reduction="none") * m.float()).sum()
    ce = None
    for s0 in range(0, H.shape[0], chunk):
        part = (checkpoint(blk, H[s0:s0 + chunk], tg[s0:s0 + chunk], mk[s0:s0 + chunk], use_reentrant=False)
                if torch.is_grad_enabled() else blk(H[s0:s0 + chunk], tg[s0:s0 + chunk], mk[s0:s0 + chunk]))
        ce = part if ce is None else ce + part
    return ce, mk.float().sum()


def global_mean(ce_sum, n_valid, world):
    """跨 rank 的按位置加权平均:分母全局归约(无梯度),梯度按 rank 求平均时正好还原。"""
    n = n_valid.detach().clone()
    if world > 1:
        dist.all_reduce(n)
    return ce_sum * world / n.clamp(min=1.0), n


def branch_logps(model, prompt: list[int], branches: list[list[int]], dev, row_chunk: int, head_chunk: int = 2048):
    """前缀共享的分支 logp 生成器:提示带梯度前向一次,分支按块产出 (分支下标, [逐词元 log p])。

    消费方逐块算损失并 backward(retain_graph=非末块),提示的图共享存活到最后一块。"""
    Lp = len(prompt)
    pid = torch.tensor([prompt], device=dev)
    h_last, kvs = model.prefix_forward(pid)
    out_w = model.out_weight()
    order = sorted(range(len(branches)), key=lambda j: len(branches[j]))
    for c0 in range(0, len(order), row_chunk):
        sub = order[c0:c0 + row_chunk]
        nmax = max(1, max(len(branches[j]) for j in sub))
        rows = []
        for j in sub:
            g = branches[j] or [prompt[-1]]
            rows.append(prompt + g + [g[-1]] * (nmax - len(g)))
        ids = torch.tensor(rows, device=dev)
        n_types = max(int(torch.unique(ids[r]).numel()) for r in range(len(sub)))
        hid = model.branch_forward(kvs, ids, Lp, n_types=n_types)          # [Gc, nmax, D]
        lps = []
        for r, j in enumerate(sub):
            n = len(branches[j])
            if n == 0:
                lps.append(torch.zeros(0, device=dev)); continue
            hh = torch.cat([h_last, hid[r, :n - 1]], 0)                     # 预测位 Lp-1 .. Lp+n-2
            tg = torch.tensor(branches[j], device=dev)
            parts = [checkpoint(lambda h_, t_: F.linear(h_, out_w).float().log_softmax(-1).gather(-1, t_[:, None]).squeeze(-1),
                                hh[s:s + head_chunk], tg[s:s + head_chunk], use_reentrant=False)
                     for s in range(0, n, head_chunk)]
            lps.append(torch.cat(parts))
        yield sub, lps


def _h2d(x, dev, dtype=torch.long):
    """主机列表 → 设备张量:锁页内存 + 非阻塞拷贝(可分页内存的 H2D 会等流上全部前序工作,等于一次同步)。"""
    return torch.tensor(x, dtype=dtype).pin_memory().to(dev, non_blocking=True)


# 分支块的开销模型(A100、0.6B、LoRA r256 全部目标,2026-10-08 实测,编译预热后):一块 ≈ 固定 35 ms(28 层前向+反向的
# 启动与小算子)+ 每个(含补齐)分支词元 (35 µs + 3.4 ns × 前缀长);整组另加前缀 3.6e-5·P + 1.7e-9·P² 秒。
# 用于两件事:组内分支怎么切块(固定开销 vs 补齐浪费),以及多卡时一步内各组分给哪张卡。
SFT_CHUNK_FIXED, SFT_TOK_BASE, SFT_TOK_PER_P = 0.035, 35e-6, 3.4e-9
SFT_PREFIX_LIN, SFT_PREFIX_QUAD = 3.6e-5, 1.7e-9
SFT_TOK_LIMIT = 36000     # 前缀 + 一块分支(含补齐)的词元上限:激活约 1.8 MB/词元(28 层),80 GB 卡上留余量


def plan_chunks(lens: list[int], P: int, max_rows: int) -> tuple[list[tuple[int, int]], float]:
    """lens 为升序的分支长度;切成连续块 [(起, 止)],最小化 Σ(固定 + 每词元开销 × 行数 × 块内最长)。
    约束:行数 ≤ max_rows,多行块的 行数 × 最长 ≤ max(2048, SFT_TOK_LIMIT − P)(单行块总允许)。返回 (切块, 估算秒数)。"""
    n = len(lens); c1 = SFT_TOK_BASE + SFT_TOK_PER_P * P; cap = max(2048, SFT_TOK_LIMIT - P)
    best = [0.0] + [math.inf] * n; cut = [0] * (n + 1)
    for j in range(1, n + 1):
        for i in range(max(0, j - max_rows), j):
            rows = j - i
            if rows > 1 and rows * lens[j - 1] > cap:
                continue
            c = best[i] + SFT_CHUNK_FIXED + c1 * rows * lens[j - 1]
            if c < best[j]:
                best[j], cut[j] = c, i
    out, j = [], n
    while j > 0:
        out.append((cut[j], j)); j = cut[j]
    return out[::-1], best[n]


def group_cost(P: int, branches: list[list[int]], sups: list[int], max_rows: int) -> float:
    """一组的估算秒数(同 group_backward 的切块)。"""
    lens = sorted(len(b) for b, s0 in zip(branches, sups) if len(b) > s0)
    return SFT_PREFIX_LIN * P + SFT_PREFIX_QUAD * P * P + plan_chunks(lens, P, max_rows)[1]


def group_backward(model, prompt: list[int], branches: list[list[int]], sups: list[int], dev, row_chunk: int,
                   scale: float, head_chunk: int = 2048) -> tuple[torch.Tensor, int]:
    """一组(共享前缀 + 若干分支)的监督损失前向与反向,返回 (损失之和(设备张量), 监督词元数);梯度乘 scale 累积到参数上。

    前缀带梯度前向一次;分支按块前向,读取前缀 K/V 与末位隐藏的断开副本(叶子张量),每块反向只把梯度累积到叶子并释放该块的图,
    全部块完成后用累积梯度对前缀的图反向一次。与逐块 backward(retain_graph=True) 数学上相同,但前缀只反传一次
    (逐块 retain_graph 时每块都把前缀的图整段再反传一遍:一组平均 2.3 块,实测整体比普通前向慢 2.56 倍)。
    输出头与交叉熵只在监督位置(分支内下标 ≥ sups[j])上算。分支按长度排序后由 plan_chunks 切块(row_chunk 为每块行数上限)。
    全程不做主机同步:类型数在主机上数(索引表宽度上界),输入/目标/取位下标每块一次锁页非阻塞拷贝,损失留在设备上。"""
    Lp = len(prompt)
    pset = set(prompt)
    h_last, kvs = model.prefix_forward(_h2d([prompt], dev), n_types=len(pset))
    leaves = [(k.detach().requires_grad_(True), v.detach().requires_grad_(True)) for k, v in kvs]
    h_leaf = h_last.detach().requires_grad_(True)
    out_w = model.out_weight()
    order = sorted((j for j in range(len(branches)) if len(branches[j]) > sups[j]), key=lambda j: len(branches[j]))
    tot = None; ntok = 0

    def head(h_, t_):
        return F.cross_entropy(F.linear(h_, out_w).float(), t_, reduction="sum")
    for c0, c1 in plan_chunks([len(branches[j]) for j in order], Lp, row_chunk)[0]:
        sub = order[c0:c1]
        nmax = max(len(branches[j]) for j in sub)
        rows = [prompt + branches[j] + [branches[j][-1]] * (nmax - len(branches[j])) for j in sub]
        # 预测分支第 p 个词元(p ≥ sups[j])的位置:p = 0 为前缀末位(拼接表第 0 行),否则为分支隐藏 hid[r, p−1]
        gidx, tg = [], []
        for r, j in enumerate(sub):
            n, s0 = len(branches[j]), sups[j]
            gidx += [0 if p == 0 else 1 + r * nmax + p - 1 for p in range(s0, n)]
            tg += branches[j][s0:n]
        nt = len(pset.union(*(branches[j] for j in sub)))
        ids = _h2d(rows, dev); sel = _h2d([gidx, tg], dev)
        hid = model.branch_forward(leaves, ids, Lp, n_types=nt)                # [Gc, nmax, D]
        hh = torch.cat([h_leaf, hid.reshape(-1, hid.shape[-1])], 0).index_select(0, sel[0])
        loss = None
        for s in range(0, len(tg), head_chunk):
            x = checkpoint(head, hh[s:s + head_chunk], sel[1, s:s + head_chunk], use_reentrant=False)
            loss = x if loss is None else loss + x
        ntok += len(tg)
        (loss * scale).backward()
        tot = loss.detach() if tot is None else tot + loss.detach()
    outs, grads = [], []
    for (k, v), (kl, vl) in zip(kvs, leaves):
        for t_, tl_ in ((k, kl), (v, vl)):
            if tl_.grad is not None:
                outs.append(t_); grads.append(tl_.grad)
    if h_leaf.grad is not None:
        outs.append(h_last); grads.append(h_leaf.grad)
    if outs:
        torch.autograd.backward(outs, grads)
    return (tot if tot is not None else torch.zeros((), device=dev)), ntok


@torch.no_grad()
def sample_group(model, prompt: list[int], G: int, max_new: int, temp: float, eos: set, seed: int, dev):
    """一条提示 × G 条采样:返回 gens(含终止符)与逐词元行为 log p(温度 temp 下的完整分布)。"""
    cap = Decoder.capacity([prompt], model.cfg.window, max_new, model.cfg.sink)
    dec = Decoder(model, G, cap, max_pos=len(prompt) + max_new + 8)
    logits = dec.prefill([prompt], rep=G)
    gen = torch.Generator(device=dev); gen.manual_seed(seed)
    gens = [[] for _ in range(G)]; lps = [[] for _ in range(G)]; alive = [True] * G
    for _ in range(max_new):
        logp = F.log_softmax(logits.float() / temp, dim=-1)
        nxt = torch.multinomial(logp.exp(), 1, generator=gen).squeeze(-1)
        lp = logp.gather(-1, nxt[:, None]).squeeze(-1)
        nl = nxt.tolist()
        for b in range(G):
            if alive[b]:
                gens[b].append(nl[b]); lps[b].append(lp[b])
                if nl[b] in eos:
                    alive[b] = False
        if not any(alive):
            break
        logits = dec.step(nl)
    del dec
    return gens, [torch.stack(x) if x else torch.zeros(0, device=dev) for x in lps]


# ------------------------------------------------------------------------------------- 预训练
def run_pretrain(a, rank, world, dev, log):
    from .data.stream import PackedStream
    if a.resume:
        a.ckpt = a.resume
    model, cfg, trainable = build_model(a, dev)
    stream = PackedStream(a.data, a.seq_len, a.batch, rank, world, a.seed, dev)
    opt = Optim(trainable, a.lr, a.weight_decay, world)
    step0 = 0
    if a.resume:
        ck = torch.load(a.resume, map_location="cpu", weights_only=False)
        opt.load_state_dict(ck["optimizer"])
        states = ck.get("rank_states")
        if states is not None:
            if len(states) != world:
                raise ValueError("预训练精确恢复要求相同卡数")
            state = states[rank]; stream.load_state(state["stream"])
            torch.set_rng_state(state["torch_rng"])
            _accel.set_rng_state(state.get("accel_rng", state.get("cuda_rng")))
        elif world == 1:
            stream.load_state(ck["stream"])
        else:
            raise ValueError("旧检查点只保存了 rank 0 数据游标，不能精确恢复多卡训练")
        step0 = int(ck["step"])
        del ck
        log("[resume] %s 起步 %d" % (a.resume, step0))
    liger_ce = None
    if a.ce_backend == "liger":
        from liger_kernel.transformers.fused_linear_cross_entropy import LigerFusedLinearCrossEntropyLoss
        liger_ce = LigerFusedLinearCrossEntropyLoss(reduction="sum")

    def save_pretrain(path, step):
        state = dict(stream=stream.state(), torch_rng=torch.get_rng_state(),
                     accel_rng=_accel.rng_state(dev))
        states = [None] * world if rank == 0 else None
        if world > 1:
            dist.gather_object(state, states, dst=0)
        else:
            states = [state]
        if rank == 0:
            save_checkpoint(model, path, step=step, optimizer=opt.state_dict(),
                            stream=state["stream"], rank_states=states)
        if world > 1:
            dist.barrier()
    log("[pretrain] 参数 %.1fM  L=%d B=%d accum=%d  每步 %d 词元×%d 卡  步数 %d"
        % (sum(p.numel() for p in model.parameters()) / 1e6, a.seq_len, a.batch, a.accum,
           a.seq_len * a.batch * a.accum, world, a.steps))
    model.train(); t0 = time.time(); win_tok = 0; hist = []
    do_compile = a.compile and _accel.compile_available()
    if a.compile and not do_compile:
        log('[pretrain] 当前 Python 不支持 torch.compile,改走 eager')
    fwd = torch.compile(model) if do_compile else model
    for step in range(step0, a.steps):
        lr = lr_at(step, a.steps, a.warmup, a.lr, a.min_lr)
        tot_loss = 0.0
        for _ in range(a.accum):
            toks, docs, mask, n_types = stream.next()
            hid = fwd(toks[:, :-1], doc_ids=docs[:, :-1] if cfg.doc_isolate else None, n_types=n_types)
            if liger_ce is None:
                ce, n = masked_ce(hid, model.out_weight(), toks[:, 1:], mask, a.ce_chunk)
            else:
                targets = toks[:, 1:].reshape(-1).masked_fill(~mask.reshape(-1).bool(), -100)
                ce = liger_ce(model.out_weight(), hid.reshape(-1, cfg.d_model), targets)
                n = mask.float().sum()
            loss, _ = global_mean(ce, n, world)
            (loss / a.accum).backward()
            tot_loss += float(loss.detach()) / a.accum
            win_tok += toks.shape[0] * a.seq_len
        gn = opt.step(lr, a.clip)
        if not math.isfinite(tot_loss):
            raise SystemExit("[pretrain] step %d loss 非有限值(%r),停训" % (step + 1, tot_loss))
        hist.append(tot_loss)
        if (step + 1) % a.log_every == 0 or step == step0:
            dt = time.time() - t0
            log("  step %6d  loss %.4f  ppl %.1f  |g| %.3f  lr %.2e  %.0f tok/s"
                % (step + 1, tot_loss, math.exp(min(20, tot_loss)), gn, lr, win_tok * world / max(1e-6, dt)))
            t0 = time.time(); win_tok = 0
        if a.save_every and (step + 1) % a.save_every == 0:
            save_pretrain(os.path.join(a.out, "step%d.pt" % (step + 1)), step + 1)
    save_pretrain(os.path.join(a.out, "final.pt"), a.steps)
    if rank == 0:
        log("[done] final.pt  末 %d 步均损失 %.4f" % (a.log_every, sum(hist[-a.log_every:]) / max(1, len(hist[-a.log_every:]))))


# ------------------------------------------------------------------------------------- 监督训练
def run_sft(a, rank, world, dev, log):
    from .data.groups import iter_groups
    model, cfg, trainable = build_model(a, dev)
    opt = Optim(trainable, a.lr, a.weight_decay, world)
    n_groups = sum(1 for _ in open(a.groups, encoding="utf-8")) * a.epochs
    est = a.steps or max(1, n_groups * 900 // (a.sup_budget * world))
    log("[sft] 组 %d  预估步 %d  每步监督词元 %d×%d  每块分支行 %d  lr %g" % (n_groups, est, a.sup_budget, world, a.sft_rows, a.lr))
    model.train(); step = 0; acc_n = 0; acc_l = 0.0; t0 = time.time(); tw = t0; win_tok = 0

    def do_step():
        nonlocal step, acc_n, acc_l, tw, win_tok
        lr = lr_at(step, est, a.warmup, a.lr, a.min_lr)
        gn = opt.step(lr, a.clip); step += 1
        if step % a.log_every == 0:
            ln = torch.stack([torch.as_tensor(acc_l, device=dev, dtype=torch.float32).reshape(()),
                              torch.tensor(float(acc_n), device=dev)])
            if world > 1:
                dist.all_reduce(ln)                                             # 本步全局(各卡分到的组不同,单卡均值随分配波动)
            now = time.time()                                                   # 词元/s/卡:前缀 + 全部分支词元(全局)÷ 卡数 ÷ 窗口时长
            log("  step %5d  组 %d/%d  loss/词元 %.4f  |g| %.3f  lr %.2e  %.0f 词元/s/卡  %.0fs"
                % (step, k, n_groups, float(ln[0] / ln[1].clamp(min=1)), gn, lr, win_tok / world / max(1e-6, now - tw), now - t0))
            tw = now; win_tok = 0
        acc_n = 0; acc_l = 0.0
        if rank == 0 and a.save_every and step % a.save_every == 0:
            save_adapter(model, os.path.join(a.out, "step%d.adapter.pt" % step), step=step, r=a.lora_r, targets=a.lora_targets)

    # 多卡分配:各卡都顺序读全部组,按文件顺序攒到全局监督词元满 sup_budget × 卡数 为一步;一步内的组按估算开销
    # (group_cost)从大到小依次交给当前累计最少的卡(LPT,确定性,各卡算出同一分配,无需通信)。组长 2k–43k 词元,
    # 一步只有十来组,边读边分(在线贪心)时最后一个大组常把一张卡拖慢;逐组跨卡求和更糟(每组都等)。
    k = 0; buf = []; gsup = 0

    def run_step_groups():
        nonlocal acc_n, acc_l
        load = [0.0] * world
        for c, g in sorted(((group_cost(len(g[0]), g[1], g[2], a.sft_rows), g) for g in buf), key=lambda x: -x[0]):
            r = min(range(world), key=lambda i: (load[i], i)); load[r] += c
            if r == rank:
                order_l, order_n = group_backward(model, g[0], g[1], g[2], dev, a.sft_rows, 1.0 / a.sup_budget)
                acc_n += order_n; acc_l += order_l
    for k, p, branches, sups in iter_groups(a.groups, 0, 1, a.start_group, a.epochs):
        buf.append((p, branches, sups))
        gsup += sum(max(0, len(b) - s0) for b, s0 in zip(branches, sups))
        win_tok += len(p) + sum(len(b) for b in branches)
        if gsup >= a.sup_budget * world:
            run_step_groups(); do_step(); buf = []; gsup = 0
            if a.steps and step >= a.steps:
                break
    if buf and not (a.steps and step >= a.steps):
        run_step_groups(); do_step()
    if rank == 0:
        if a.lora_r:
            save_adapter(model, os.path.join(a.out, "final.adapter.pt"), step=step, r=a.lora_r, targets=a.lora_targets)
        else:
            save_checkpoint(model, os.path.join(a.out, "final.pt"), step=step)
        log("[done] steps=%d" % step)


# ------------------------------------------------------------------------------------- 强化训练
def run_grpo(a, rank, world, dev, log):
    from .data.pool import load_pool
    from .eval.judge import hit, hit2, norm, reward2
    from transformers import AutoTokenizer
    tk = AutoTokenizer.from_pretrained(a.tokenizer)
    model, cfg, trainable = build_model(a, dev)
    opt = Optim(trainable, a.lr, 0.0, world)
    pool = load_pool(a.pool)
    eos = set(int(x) for x in a.eos.split(","))
    rng = random.Random(a.seed + rank * 10007)
    ln_b = math.log(a.beta)
    logf = open(os.path.join(a.out, "grpo_log.jsonl"), "a") if rank == 0 else None
    t0 = time.time()
    log("[grpo] 题池 %d  每 rank 每迭代 %d 题 × %d 采样  迭代 %d" % (len(pool), a.pbatch, a.group, a.iters))
    for it in range(a.iters):
        model.eval(); entries = []
        stat = dict(r=0.0, groups=0, var=0, mask=0, tok=0, inval=0)
        t_roll = time.time()
        for _ in range(a.pbatch):
            pid, gold = pool[rng.randrange(len(pool))]
            gens, lps = sample_group(model, pid, a.group, a.max_new, a.temp, eos,
                                     a.seed + it * 1009 + rank * 65537, dev)
            if sum(1 for g in gens if g and g[-1] in eos) < a.vmin * len(gens):
                stat["inval"] += 1; continue                          # 截断主导的组不进训练
            texts = [tk.decode(g) for g in gens]
            mat = norm(tk.decode(pid))
            rs = [reward2(gold, t, mat) if a.reward2 else (1.0 if hit(gold, t) else 0.0) for t in texts]
            stat["r"] += sum(rs) / len(rs); stat["groups"] += 1
            if max(rs) == min(rs):
                continue                                                # 零方差组无信号
            stat["var"] += 1
            mu = sum(rs) / len(rs); sd = (sum((x - mu) ** 2 for x in rs) / len(rs)) ** 0.5
            entries.append((pid, gens, lps, [(x - mu) / (sd + 1e-6) for x in rs]))
        _accel.synchronize(); t_roll = time.time() - t_roll
        t_upd = time.time(); model.train(); nup = 0
        for pid, gens, lps_roll, adv in entries:
            uq = {}
            for j, g in enumerate(gens):
                if g:
                    uq.setdefault(tuple(g), [0, j])[0] += 1               # 逐字相同的采样折成权重
            rows = list(uq.values())
            glist = [gens[j] for _, j in rows]
            nch = (len(glist) + a.row_chunk - 1) // a.row_chunk
            did = False
            for ci, (sub, lps_tr) in enumerate(branch_logps(model, pid, glist, dev, a.row_chunk)):
                loss = None
                for r, gi in enumerate(sub):
                    cnt, j = rows[gi]
                    lb = lps_roll[j].to(lps_tr[r].dtype)
                    logratio = lps_tr[r] - lb.detach()
                    rho = logratio.exp()
                    keep = logratio.detach().abs() <= ln_b                 # 失配词元零权重
                    stat["mask"] += cnt * int((~keep).sum()); stat["tok"] += cnt * keep.numel()
                    A = adv[j]
                    per = torch.min(rho * A, rho.clamp(1 - a.eps_low, 1 + a.eps_high) * A) * keep
                    lj = -per.sum() / max(1, int(keep.sum())) * cnt
                    loss = lj if loss is None else loss + lj
                if loss is not None:
                    (loss / max(1, len(entries))).backward(retain_graph=(ci < nch - 1)); did = True
            nup += int(did)
        gs = torch.tensor([stat["mask"], stat["tok"], stat["var"], stat["groups"], nup, stat["r"], stat["inval"]],
                          dtype=torch.float64, device=dev)
        if world > 1:
            dist.all_reduce(gs)
        gn = opt.step(a.lr, a.clip) if int(gs[4]) else 0.0               # 无更新组时仍同步(零梯度)
        _accel.synchronize()
        mrate = float(gs[0]) / max(1.0, float(gs[1]))
        rec = dict(it=it, r=round(float(gs[5]) / max(1.0, float(gs[3])), 3), var=int(gs[2]), groups=int(gs[3]),
                   nup=int(gs[4]), mask=round(mrate, 4), inval=int(gs[6]), roll_s=round(t_roll, 1),
                   upd_s=round(time.time() - t_upd, 1), t=round(time.time() - t0))
        if rank == 0:
            logf.write(json.dumps(rec) + "\n"); logf.flush()
            if it % a.log_every == 0:
                log("it %4d  r %.3f  var %d/%d  mask %.1f%%  |g| %.3f  roll %.1fs upd %.1fs  %ds"
                    % (it, rec["r"], rec["var"], rec["groups"], 100 * mrate, gn, rec["roll_s"], rec["upd_s"], rec["t"]))
        if mrate > a.mask_gate:
            raise SystemExit("[gate] 失配掩蔽率 %.1f%% 超过 %.0f%%,数值路径异常,停训" % (100 * mrate, 100 * a.mask_gate))
        if rank == 0 and a.save_every and (it + 1) % a.save_every == 0:
            save_adapter(model, os.path.join(a.out, "it%d.adapter.pt" % (it + 1)), it=it + 1, r=a.lora_r, targets=a.lora_targets)
    if rank == 0:
        save_adapter(model, os.path.join(a.out, "last.adapter.pt"), it=a.iters, r=a.lora_r, targets=a.lora_targets)
        log("[done] iters=%d" % a.iters)


# ------------------------------------------------------------------------------------- 入口
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="mode", required=True)

    def common(p):
        p.add_argument("--ckpt", default=None, help="PTE 或旧原生检查点")
        p.add_argument("--arch", default=None, help="新建模型:vocab_size=..,d_model=..,n_layers=..,n_heads=..,n_kv_heads=..,head_dim=..,d_ff=..[,rope_base=..,qk_norm=..,tie_embeddings=..]")
        p.add_argument("--out", required=True)
        p.add_argument("--window", type=int, default=None); p.add_argument("--attention", default=None, choices=[None, "pte", "full"])
        p.add_argument("--sink", type=int, default=None); p.add_argument("--win_only", type=int, default=None)
        p.add_argument("--doc_isolate", type=int, default=None)
        p.add_argument("--layer_rules", default=None, help="逐层读取规则,如 pte*27,full*1(只覆盖配置,不改权重)")
        p.add_argument("--lora_r", type=int, default=0); p.add_argument("--lora_targets", default=LORA_TARGETS_ALL)
        p.add_argument("--adapter", default=None)
        p.add_argument("--grad_ckpt", type=int, default=0)
        p.add_argument("--compile", type=int, default=0, help="pretrain:torch.compile 整个模型(注意力为不透明自定义算子)")
        p.add_argument("--lr", type=float, default=3e-4); p.add_argument("--min_lr", type=float, default=3e-5)
        p.add_argument("--warmup", type=int, default=100); p.add_argument("--weight_decay", type=float, default=0.01)
        p.add_argument("--clip", type=float, default=1.0); p.add_argument("--steps", type=int, default=0)
        p.add_argument("--save_every", type=int, default=0); p.add_argument("--log_every", type=int, default=10)
        p.add_argument("--seed", type=int, default=0)
        p.add_argument("--row_chunk", type=int, default=4, help="分支前向每块行数")
        p.add_argument("--ce_chunk", type=int, default=4096)

    p = sub.add_parser("pretrain"); common(p)
    p.add_argument("--data", required=True); p.add_argument("--seq_len", type=int, required=True)
    p.add_argument("--batch", type=int, default=1); p.add_argument("--accum", type=int, default=1)
    p.add_argument("--resume", default=None)
    p.add_argument("--ce_backend", choices=["torch", "liger"], default="torch",
                   help="liger:融合词表投影与交叉熵，需安装 liger-kernel")

    p = sub.add_parser("sft"); common(p)
    p.add_argument("--groups", required=True); p.add_argument("--sup_budget", type=int, default=6144, help="每卡每步监督词元数")
    p.add_argument("--sft_rows", type=int, default=12, help="一块同时前向的分支行数上限(块内按长度排序后补齐到最长,由 plan_chunks 按开销模型切块)")
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--start_group", type=int, default=0, help="跳过前 N 组(续训接数据流;不叫 --start:torchrun 会把它当成自己 --start-method 的缩写而拒绝启动)")

    p = sub.add_parser("grpo"); common(p)
    p.add_argument("--pool", required=True); p.add_argument("--tokenizer", required=True)
    p.add_argument("--iters", type=int, default=500); p.add_argument("--pbatch", type=int, default=4)
    p.add_argument("--group", type=int, default=16); p.add_argument("--max_new", type=int, default=96)
    p.add_argument("--temp", type=float, default=1.0); p.add_argument("--beta", type=float, default=2.0)
    p.add_argument("--eps_low", type=float, default=0.2); p.add_argument("--eps_high", type=float, default=0.28)
    p.add_argument("--vmin", type=float, default=0.5); p.add_argument("--reward2", type=int, default=1)
    p.add_argument("--mask_gate", type=float, default=0.2); p.add_argument("--eos", default="151643,151645")
    a = ap.parse_args()
    if a.mode in ("sft", "grpo") and a.lr == 3e-4:
        a.lr, a.min_lr = (2e-5, 2e-6) if a.mode == "sft" else (2e-6, 2e-6)
    rank, world, local = dist_init()
    dev = _accel.device(local)
    torch.manual_seed(a.seed + rank)
    os.makedirs(a.out, exist_ok=True)
    log = Log(a.out, rank)
    log("[args] " + json.dumps(vars(a), ensure_ascii=False))
    {"pretrain": run_pretrain, "sft": run_sft, "grpo": run_grpo}[a.mode](a, rank, world, dev, log)
    if world > 1:
        dist.barrier(); dist.destroy_process_group()


if __name__ == "__main__":
    main()
