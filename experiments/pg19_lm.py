"""
Ledger Table 3 Replacement — PG19 From-Scratch Language Modeling (6L / 12L / 24L, 1B tokens, Llama-2 32k):
  Exact match to Ledger paper Section 4.2 (Table 3) & Appendix B (appendix.tex line 150):
    - PG19 first 10 train shards (~1.31B tokens) + 150 held-out books (val + test)
    - Architecture: d=512, H=4, hd=128, d_ff=1408, vocab=32000, W=512, rope_base=100000.0, mode=crope_logn
    - Training: 7,630 steps x (batch=16 sequences of 8,192 tokens = 131,072 tok/step) = 1.000B tokens!
      lr = 6e-4 cosine decay -> 6e-5, warmup 200 steps, weight_decay=0.1 (0 on 1D params)
    - Evaluation on held-out PG19 books:
        * Exact Table 3: 512 x 8k windows -> PPL, top-1 acc, top-5 acc, predictive entropy (nat)
        * PLUS Zero-Shot Long-Context Extrapolation: 32k (64 windows) & 64k (32 windows) PPL!
"""
import argparse, json, math, os, time
import numpy as np
import torch
import torch.nn.functional as F

from ruler_8k_extrap import UnifiedLedgerModel, RMSNorm, _apply_rope
from pte.chunked_ce import FastTritonChunkedCEFn


class FullAttnBlock(torch.nn.Module):
    def __init__(self, d_model=512, n_heads=4, d_ff=1408):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.attn_norm = RMSNorm(d_model)
        self.qkv = torch.nn.Linear(d_model, 3 * d_model, bias=False)
        self.o_proj = torch.nn.Linear(d_model, d_model, bias=False)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        self.ffn_norm = RMSNorm(d_model)
        self.gate_up = torch.nn.Linear(d_model, 2 * d_ff, bias=False)
        self.down = torch.nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x, cos, sin):
        B, T, D = x.shape
        h = self.attn_norm(x)
        qkv = self.qkv(h).view(B, T, 3, self.n_heads, self.head_dim)
        q, k, v = qkv[:, :, 0].contiguous(), qkv[:, :, 1].contiguous(), qkv[:, :, 2].contiguous()
        q, k = _apply_rope(self.q_norm(q), cos, sin), _apply_rope(self.k_norm(k), cos, sin)
        q = q.transpose(1, 2); k = k.transpose(1, 2); v = v.transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(B, T, D)
        x = x + self.o_proj(out)
        g, u = self.gate_up(self.ffn_norm(x)).chunk(2, dim=-1)
        return x + self.down(F.silu(g) * u)


class FullAttnModel(torch.nn.Module):
    def __init__(self, vocab_size=32000, n_layers=12, d_model=512, n_heads=4, d_ff=1408, rope_base=100000.0):
        super().__init__()
        self.d_model = d_model
        self.head_dim = d_model // n_heads
        self.rope_base = rope_base
        self.embed = torch.nn.Embedding(vocab_size, d_model)
        self.blocks = torch.nn.ModuleList([FullAttnBlock(d_model, n_heads, d_ff) for _ in range(n_layers)])
        self.norm_f = RMSNorm(d_model)
        self.lm_head = torch.nn.Linear(d_model, vocab_size, bias=False)
        self._rope_cache = {}
        rs = 1.0 / math.sqrt(2.0 * n_layers)
        torch.nn.init.normal_(self.embed.weight, 0.0, 0.02)
        torch.nn.init.normal_(self.lm_head.weight, 0.0, 0.02)
        for blk in self.blocks:
            for m in (blk.qkv, blk.gate_up): torch.nn.init.normal_(m.weight, 0.0, 0.02)
            for m in (blk.o_proj, blk.down): torch.nn.init.normal_(m.weight, 0.0, 0.02 * rs)

    def _get_rope(self, T, device, yarn_scale=1.0):
        key = (T, device, yarn_scale)
        if key not in self._rope_cache:
            inv = 1.0 / (self.rope_base ** (torch.arange(0, self.head_dim, 2, device=device, dtype=torch.float32) / self.head_dim))
            if yarn_scale > 1.0:
                inv = inv / yarn_scale
            ang = torch.arange(T, device=device, dtype=torch.float32)[:, None] * inv[None, :]
            self._rope_cache[key] = (torch.cos(ang), torch.sin(ang))
        return self._rope_cache[key]

    def forward_hidden(self, ids, yarn_scale=1.0):
        B, T = ids.shape
        cos, sin = self._get_rope(T, ids.device, yarn_scale=yarn_scale)
        x = self.embed(ids)
        for blk in self.blocks:
            x = blk(x, cos, sin)
        return self.norm_f(x)

    def answer_logits(self, ids, b_idx, t_idx, yarn_scale=1.0):
        h = self.forward_hidden(ids, yarn_scale=yarn_scale)
        return F.linear(h[b_idx, t_idx - 1], self.lm_head.weight).float()


@torch.no_grad()
def eval_pg19_full(m, va, T, n_win, detailed=False):
    m.eval()
    loss_sum = 0.0
    top1_ok = 0
    top5_ok = 0
    ent_sum = 0.0
    tok_cnt = 0
    c = 0
    max_w = (len(va) - 1) // T
    idxs = np.linspace(0, max_w - 1, min(n_win, max_w), dtype=int)
    for idx in idxs:
        s = int(idx) * T
        if s + T + 1 > len(va):
            break
        ch = va[s:s + T + 1].astype(np.int64)
        x = torch.from_numpy(ch[:-1]).view(1, T).cuda()
        y = torch.from_numpy(ch[1:]).view(1, T).cuda()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            h = m.forward_hidden(x)
            if not detailed:
                loss_sum += FastTritonChunkedCEFn.apply(h.reshape(-1, m.d_model), m.lm_head.weight, y.reshape(-1), 2048, False).item()
            else:
                # Chunked exact CE + top-1 + top-5 + predictive entropy (nat)
                h2 = h.reshape(-1, m.d_model)
                y2 = y.reshape(-1)
                w_loss = 0.0
                for cs in range(0, T, 2048):
                    ce_end = min(cs + 2048, T)
                    logits = F.linear(h2[cs:ce_end], m.lm_head.weight).float()
                    logp = F.log_softmax(logits, dim=-1)
                    probs = logp.exp()
                    tgt = y2[cs:ce_end]
                    w_loss += F.nll_loss(logp, tgt, reduction="sum").item()
                    top5 = logits.topk(5, dim=-1).indices
                    top1_ok += (top5[:, 0] == tgt).sum().item()
                    top5_ok += (top5 == tgt[:, None]).any(dim=-1).sum().item()
                    ent_sum += (-(probs * logp).sum(dim=-1)).sum().item()
                    tok_cnt += (ce_end - cs)
                loss_sum += w_loss / T
        c += 1
    avg_loss = loss_sum / max(c, 1)
    ppl = round(math.exp(min(avg_loss, 20.0)), 2)
    if detailed:
        return {
            "ppl": ppl,
            "nll": round(avg_loss, 4),
            "top1": round(100.0 * top1_ok / max(tok_cnt, 1), 2),
            "top5": round(100.0 * top5_ok / max(tok_cnt, 1), 2),
            "entropy_nat": round(ent_sum / max(tok_cnt, 1), 3),
            "windows": c,
        }
    return {"ppl": ppl, "windows": c}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", type=int, required=True, choices=[6, 12, 24])
    ap.add_argument("--mode", default="crope_logn", choices=["crope_logn", "full_attn"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=7630)
    ap.add_argument("--out", required=True)
    ap.add_argument("--data-dir", default="data/pg19_l2")
    args = ap.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.manual_seed(args.seed); np.random.seed(args.seed)

    tr = np.memmap(os.path.join(args.data_dir, "train_pg19_l2.bin"), dtype=np.uint16, mode="r")
    va = np.memmap(os.path.join(args.data_dir, "val_pg19_l2.bin"), dtype=np.uint16, mode="r")

    if args.mode == "full_attn":
        m = FullAttnModel(vocab_size=32000, n_layers=args.layers, d_model=512, n_heads=4, d_ff=1408, rope_base=100000.0).cuda()
    else:
        m = UnifiedLedgerModel(vocab_size=32000, n_layers=args.layers, d_model=512, n_heads=4, d_ff=1408,
                               W=512, mode="crope_logn", tie=False, rope_base=100000.0).cuda()
    n_p = sum(p.numel() for p in set(m.parameters())) / 1e6
    decay = [p for p in set(m.parameters()) if p.ndim >= 2]
    nodecay = [p for p in set(m.parameters()) if p.ndim < 2]
    lr, min_lr, warmup = 6e-4, 6e-5, 200
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.1}, {"params": nodecay, "weight_decay": 0.0}],
                            lr=lr, betas=(0.9, 0.95), fused=True)

    # Exact Ledger PG19 batch: 16 x 8192 = 131,072 tokens/step (7,630 steps = 1.000B tokens)
    # CRITICAL: Shuffle 8k windows across ALL 12,440 books so every batch has 16 different books (not 1 single book!)
    micro = 2 if args.layers <= 12 else 1
    ga = 16 // micro
    n_win = (len(tr) - 1) // 8192
    rng_shuf = np.random.default_rng(args.seed + 2026)
    win_perm = rng_shuf.permutation(n_win)
    w_ptr = 0
    print(f"=== LEDGER TABLE-3 PG19 [L={args.layers} | {args.mode} | {n_p:.2f}M | steps={args.steps} (~1B tok, shuffled {n_win} windows) | seed={args.seed}] ===", flush=True)

    t0 = time.time()
    curve = {}
    for step in range(1, args.steps + 1):
        m.train()
        cur_lr = (lr * step / warmup) if step <= warmup else (min_lr + 0.5 * (lr - min_lr) * (1.0 + math.cos(math.pi * (step - warmup) / max(1, args.steps - warmup))))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr
        opt.zero_grad(set_to_none=True)
        loss_sum = 0.0
        for _ in range(ga):
            if w_ptr + micro > n_win:
                win_perm = rng_shuf.permutation(n_win)
                w_ptr = 0
            xs, ys = [], []
            for wi in win_perm[w_ptr:w_ptr + micro]:
                s = int(wi) * 8192
                ch = tr[s:s + 8193].astype(np.int64)
                xs.append(ch[:-1]); ys.append(ch[1:])
            w_ptr += micro
            x = torch.from_numpy(np.stack(xs, axis=0)).cuda(non_blocking=True)
            y = torch.from_numpy(np.stack(ys, axis=0)).cuda(non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                h = m.forward_hidden(x)
                loss = FastTritonChunkedCEFn.apply(h.reshape(-1, 512), m.lm_head.weight, y.reshape(-1), 2048, False) / ga
            loss.backward()
            loss_sum += loss.item()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()

        if step % 1000 == 0 or step == args.steps:
            p8 = eval_pg19_full(m, va, 8192, 32, detailed=False)["ppl"]
            tok_m = round(step * 16 * 8192 / 1e6, 1)
            curve[str(step)] = {"tok_m": tok_m, "train_loss": round(loss_sum, 4), "val8k_ppl": p8}
            print(f"  [PG19 L={args.layers}] step {step:4d}/{args.steps} ({tok_m:6.1f}M) | tr={loss_sum:.4f} | val8k={p8:6.2f} | {time.time()-t0:6.1f}s", flush=True)

    torch.save(m.state_dict(), args.out.replace(".json", ".pt"))
    ev_8k = eval_pg19_full(m, va, 8192, 512, detailed=True)
    ev_32k = eval_pg19_full(m, va, 32768, 64, detailed=False)
    ev_64k = eval_pg19_full(m, va, 65536, 32, detailed=False)
    res = {
        "layers": args.layers, "mode": args.mode, "tokenizer": "llama2_32k", "params_m": round(n_p, 2),
        "W": 512 if args.mode != "full_attn" else 0, "seed": args.seed, "steps": args.steps, "sec": round(time.time() - t0, 1),
        "curve": curve, "eval_8k_512win": ev_8k, "eval_32k_64win": ev_32k, "eval_64k_32win": ev_64k,
    }
    with open(args.out, "w") as f:
        json.dump(res, f, indent=2)
    print(f"=== FINAL [PG19 L={args.layers} s={args.seed}] === 8k={ev_8k} | 32k={ev_32k} | 64k={ev_64k}", flush=True)


if __name__ == "__main__":
    main()
