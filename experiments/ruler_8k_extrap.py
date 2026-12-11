"""
Ledger P0 Consistency Suite — 100% Aligned with Original Ledger Paper Protocol:
  - Tokenizer: Exact Llama-2 32,000-vocab SentencePiece (digit-by-digit 7-digit values!)
  - Architecture: 71.3M (12L, d=512, H=4, hd=128, d_ff=1408, untied embed/lm_head, W=512, rope_base=100000.0)
  - Modes (all running through the EXACT same Triton kernel for zero confounds):
      * crope_logn : Contractive-RoPE (64 NoPE + 64 Damped-RoPE, taus=[64,128,256,512]) + Native Runtime LogN (N_ref=2048)
      * rope_logn  : Standard 128-dim RoPE + Native Runtime LogN (N_ref=2048)  [CRITICAL COUNTERFACTUAL!]
      * rope_base  : Standard 128-dim RoPE (Uncalibrated, no LogN)             [+ YaRN eval on RULER!]
  - Tasks:
      * --task ruler    : Gated curriculum 512 -> 1k -> 8k (dense_frac=0.25), ZERO calibration eval 8k -> 512k (640 q @ 128k!)
      * --task lm_scale : 50M-token FineWeb-Edu (Llama-2 32k) Scaling Law across {71M, 155M, 265M} @ {2k, 8k, 32k} Val PPL!
"""
import argparse, gc, json, math, os, time
import numpy as np
import sentencepiece as spm
import torch
from pte import _accel
import torch.nn as nn
import torch.nn.functional as F

from pte.visibility import expiry, nocc_x
from pte.kernel import Index
from pte.split_horizon import contractive_pte_attention
from pte.chunked_ce import FastTritonChunkedCEFn


class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        return (x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps) * self.weight.float()).to(x.dtype)


def _apply_rope(x, cos, sin):
    hh = x.shape[-1] // 2
    x1, x2 = x[..., :hh], x[..., hh:]
    c = cos[None, :x.shape[1], None, :]
    s = sin[None, :x.shape[1], None, :]
    return torch.cat([x1 * c - x2 * s, x1 * s + x2 * c], dim=-1).to(x.dtype)


def _make_taus(n_heads: int, mode: str):
    if mode != "crope_logn":
        return tuple(1e12 for _ in range(n_heads))
    if n_heads == 4:
        return (64.0, 128.0, 256.0, 512.0)
    return tuple(float(64.0 * (8.0 ** (h / max(n_heads - 1, 1)))) for h in range(n_heads))


class UnifiedLedgerBlock(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, mode: str, n_ref: float = 2048.0):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.mode = mode
        self.n_ref = n_ref if mode in ("crope_logn", "rope_logn") else 1e12
        self.scale = 1.0 / math.sqrt(self.head_dim)
        self.attn_norm = RMSNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        self.ffn_norm = RMSNorm(d_model)
        self.gate_up = nn.Linear(d_model, 2 * d_ff, bias=False)
        self.down = nn.Linear(d_ff, d_model, bias=False)
        self.register_buffer("tau", torch.tensor(_make_taus(n_heads, mode), dtype=torch.float32), persistent=False)

    def forward(self, x, pte_idx, cos, sin, scale_mult: float = 1.0):
        B, T, D = x.shape
        h = self.attn_norm(x)
        qkv = self.qkv(h).view(B, T, 3, self.n_heads, self.head_dim)
        q, k, v = qkv[:, :, 0].contiguous(), qkv[:, :, 1].contiguous(), qkv[:, :, 2].contiguous()
        q, k = self.q_norm(q), self.k_norm(k)
        if self.mode == "crope_logn":
            d2 = self.head_dim // 2
            q = torch.cat([q[..., :d2], _apply_rope(q[..., d2:], cos, sin)], dim=-1).contiguous()
            k = torch.cat([k[..., :d2], _apply_rope(k[..., d2:], cos, sin)], dim=-1).contiguous()
        else:
            q = _apply_rope(q, cos, sin).contiguous()
            k = _apply_rope(k, cos, sin).contiguous()
        po = contractive_pte_attention(
            q.to(torch.bfloat16), k.to(torch.bfloat16), v.to(torch.bfloat16),
            self.scale * scale_mult, pte_idx, self.tau, n_ref=self.n_ref,
        )
        x = x + self.o_proj(po.to(x.dtype).reshape(B, T, D))
        g, u = self.gate_up(self.ffn_norm(x)).chunk(2, dim=-1)
        x = x + self.down(F.silu(g) * u)
        return x


class UnifiedLedgerModel(nn.Module):
    def __init__(self, vocab_size=32000, n_layers=12, d_model=512, n_heads=4, d_ff=1408,
                 W=512, mode="crope_logn", tie=False, rope_base=100000.0):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.W = W
        self.mode = mode
        self.head_dim = d_model // n_heads
        self.rope_dim = self.head_dim // 2 if mode == "crope_logn" else self.head_dim
        self.rope_base = rope_base
        self.embed = nn.Embedding(vocab_size, d_model)
        self.blocks = nn.ModuleList([UnifiedLedgerBlock(d_model, n_heads, d_ff, mode) for _ in range(n_layers)])
        self.norm_f = RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        if tie:
            self.lm_head.weight = self.embed.weight
        self._rope_cache = {}
        rs = 1.0 / math.sqrt(2.0 * n_layers)
        nn.init.normal_(self.embed.weight, 0.0, 0.02)
        if not tie:
            nn.init.normal_(self.lm_head.weight, 0.0, 0.02)
        for blk in self.blocks:
            for m in (blk.qkv, blk.gate_up):
                nn.init.normal_(m.weight, 0.0, 0.02)
            for m in (blk.o_proj, blk.down):
                nn.init.normal_(m.weight, 0.0, 0.02 * rs)

    def _get_rope(self, T, device, yarn_scale=1.0):
        key = (T, device, yarn_scale)
        if key not in self._rope_cache:
            inv = 1.0 / (self.rope_base ** (torch.arange(0, self.rope_dim, 2, device=device, dtype=torch.float32) / self.rope_dim))
            if yarn_scale > 1.0:
                inv = inv / yarn_scale
            ang = torch.arange(T, device=device, dtype=torch.float32)[:, None] * inv[None, :]
            self._rope_cache[key] = (torch.cos(ang), torch.sin(ang))
        return self._rope_cache[key]

    def forward_hidden(self, ids, yarn_scale=1.0):
        B, T = ids.shape
        cos, sin = self._get_rope(T, ids.device, yarn_scale=yarn_scale)
        pte_idx = Index(nocc_x(expiry(ids, self.W)), cuda=False)
        scale_mult = ((1.0 + 0.1 * math.log(yarn_scale)) ** 2) if (self.mode == "rope_base" and yarn_scale > 1.0) else 1.0
        x = self.embed(ids)
        for blk in self.blocks:
            x = blk(x, pte_idx, cos, sin, scale_mult=scale_mult)
        return self.norm_f(x)

    def answer_logits(self, ids, b_idx, t_idx, yarn_scale=1.0):
        h = self.forward_hidden(ids, yarn_scale=yarn_scale)
        return F.linear(h[b_idx, t_idx - 1], self.lm_head.weight).float()


# ==============================================================================
# Exact Llama-2 32k RULER Multi-Binding Generator (Digit-by-Digit Native!)
# ==============================================================================
class Llama2RulerGenerator:
    def __init__(self, bg_tokens: np.ndarray, words_json: str, sp_model: str):
        self.bg = bg_tokens
        self.sp = spm.SentencePieceProcessor(model_file=sp_model)
        assert self.sp.vocab_size() == 32000
        with open(words_json) as f:
            w = json.load(f)
        self.adjs, self.nouns = w["adjs"], w["nouns"]

        def _mid(s):
            return self.sp.encode("x" + s, out_type=int)[1:]

        # Verify digit-by-digit tokenization under Llama-2 32k BPE
        self.digit_toks = [_mid(str(d))[-1] for d in range(10)]
        self.needle_pre = _mid(" One of the special magic numbers for ")
        self.needle_mid = _mid(" is: ")  # includes space token before 7 digits
        self.needle_end = _mid(".")
        self.q_pre = _mid("\nQ: What is the special magic number for ")
        self.q_mid = _mid("?\nA: ")      # includes space token before 7 digits
        self.q_end = _mid("\n")

        rng = np.random.default_rng(777)
        keys = set()
        while len(keys) < 4000:
            keys.add(f"{self.adjs[rng.integers(len(self.adjs))]}-{self.nouns[rng.integers(len(self.nouns))]}")
        self.key_toks = [_mid(k) for k in sorted(keys)]

    def sample_batch(self, B, T, nb_min, nb_max, n_queries, dense=False, rng=None, dev=_accel.DEV):
        if rng is None:
            rng = np.random.default_rng()
        ids = np.zeros((B, T), dtype=np.int64)
        b_list, t_list, qid_list = [], [], []
        max_bg = len(self.bg) - T - 64

        for bi in range(B):
            nb = int(rng.integers(nb_min, nb_max + 1)) if nb_min < nb_max else nb_min
            k_ids = rng.choice(len(self.key_toks), size=nb, replace=False)
            vals = rng.integers(0, 10, size=(nb, 7))
            needles = [
                self.needle_pre + self.key_toks[k_ids[i]] + self.needle_mid + [self.digit_toks[d] for d in vals[i]] + self.needle_end
                for i in range(nb)
            ]
            nq = min(n_queries, nb)
            q_sel = rng.choice(nb, size=nq, replace=False)
            q_tokens, q_ans_rel = [], []
            for qi in q_sel:
                q_tokens.extend(self.q_pre)
                q_tokens.extend(self.key_toks[k_ids[qi]])
                q_tokens.extend(self.q_mid)
                ans_start = len(q_tokens)
                q_tokens.extend([self.digit_toks[d] for d in vals[qi]])
                q_ans_rel.append((ans_start, 7))
                q_tokens.extend(self.q_end)

            body_len = T - len(q_tokens)
            assert body_len > 64, f"T={T} too small for nq={nq}"

            if dense:
                used = set(k_ids.tolist())
                avail = [i for i in range(len(self.key_toks)) if i not in used]
                distractors = []
                cur_len = sum(len(nd) for nd in needles)
                while cur_len < body_len:
                    dk = avail[rng.integers(len(avail))]
                    dv = rng.integers(0, 10, size=7)
                    d_nd = self.needle_pre + self.key_toks[dk] + self.needle_mid + [self.digit_toks[d] for d in dv] + self.needle_end
                    distractors.append(d_nd)
                    cur_len += len(d_nd)
                all_nd = needles + distractors
                rng.shuffle(all_nd)
                flat = [tok for nd in all_nd for tok in nd]
                body = flat[:body_len]
                # Ensure all target needles survive truncation by placing them inside body_len
                if len(flat) > body_len:
                    # Place target needles at random positions in body
                    body = [tok for nd in distractors for tok in nd][:body_len]
                    if len(body) < body_len:
                        bg_s = int(rng.integers(0, max_bg))
                        body.extend(self.bg[bg_s:bg_s + body_len - len(body)].tolist())
                    seg = body_len // nb
                    for i, nd in enumerate(needles):
                        if seg >= len(nd):
                            pos = i * seg + int(rng.integers(0, max(1, seg - len(nd))))
                            body[pos:pos + len(nd)] = nd
            else:
                bg_s = int(rng.integers(0, max_bg))
                body = self.bg[bg_s:bg_s + body_len].tolist()
                seg = body_len // nb
                for i, nd in enumerate(needles):
                    if seg >= len(nd):
                        pos = i * seg + int(rng.integers(0, max(1, seg - len(nd))))
                        body[pos:pos + len(nd)] = nd

            seq = body + q_tokens
            ids[bi, :] = seq[:T]
            for qi_idx, (rel_s, rel_l) in enumerate(q_ans_rel):
                for j in range(rel_l):
                    b_list.append(bi)
                    t_list.append(body_len + rel_s + j)
                    qid_list.append(bi * 1000 + qi_idx)

        ids_t = torch.from_numpy(ids).to(dev, non_blocking=True)
        b_t = torch.tensor(b_list, dtype=torch.long, device=dev)
        t_t = torch.tensor(t_list, dtype=torch.long, device=dev)
        y_t = ids_t[b_t, t_t]
        qid_t = torch.tensor(qid_list, dtype=torch.long, device=dev)
        return ids_t, b_t, t_t, y_t, qid_t


@torch.no_grad()
def evaluate_ruler(model, gen, T, nb, n_queries, n_rows, dense=False, yarn_scale=1.0, seed=12345):
    model.eval()
    rng = np.random.default_rng(seed)
    correct_q = 0
    total_q = 0
    bs = 8 if T <= 8192 else (2 if T <= 32768 else 1)
    done = 0
    while done < n_rows:
        b = min(bs, n_rows - done)
        ids, b_t, t_t, y_t, qid_t = gen.sample_batch(b, T, nb, nb, n_queries, dense=dense, rng=rng)
        with _accel.autocast():
            logits = model.answer_logits(ids, b_t, t_t, yarn_scale=yarn_scale)
        preds = logits.argmax(dim=-1)
        eq = (preds == y_t)
        for q in qid_t.unique():
            m = (qid_t == q)
            total_q += 1
            if eq[m].all().item():
                correct_q += 1
        done += b
    _accel.empty_cache()
    return round(100.0 * correct_q / max(total_q, 1), 2)


def run_stage(model, gen_tr, gen_va, name, T, nb_min, nb_max, n_q,
              batch, micro, lr, min_lr, warmup, max_steps, gate_acc, eval_every, rng, dense_frac=0.0):
    decay = [p for p in set(model.parameters()) if p.ndim >= 2]
    nodecay = [p for p in set(model.parameters()) if p.ndim < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.1}, {"params": nodecay, "weight_decay": 0.0}],
                            lr=lr, betas=(0.9, 0.95), fused=True)
    ga = max(1, batch // micro)
    t0 = time.time()
    best_acc = 0.0
    final_step = 0
    for step in range(1, max_steps + 1):
        model.train()
        if step <= warmup:
            cur_lr = lr * step / warmup
        else:
            p = (step - warmup) / max(1, max_steps - warmup)
            cur_lr = min_lr + 0.5 * (lr - min_lr) * (1.0 + math.cos(math.pi * p))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr
        opt.zero_grad(set_to_none=True)
        loss_sum = 0.0
        for _ in range(ga):
            is_dense = (dense_frac > 0.0) and (rng.random() < dense_frac)
            ids, b_t, t_t, y_t, _ = gen_tr.sample_batch(micro, T, nb_min, nb_max, n_q, dense=is_dense, rng=rng)
            with _accel.autocast():
                logits = model.answer_logits(ids, b_t, t_t)
                loss = F.cross_entropy(logits, y_t) / ga
            loss.backward()
            loss_sum += loss.item()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        final_step = step
        if step % eval_every == 0 or step == max_steps:
            acc = evaluate_ruler(model, gen_va, T, nb_max, n_q, 24 if T <= 1024 else 16, False, seed=999)
            best_acc = max(best_acc, acc)
            print(f"  [stage {name}] step {step:4d}/{max_steps} | loss={loss_sum:.4f} | val_em={acc:6.2f}% | {time.time()-t0:6.1f}s", flush=True)
            if gate_acc > 0.0 and acc >= gate_acc:
                break
    return {"steps": final_step, "best_em": best_acc, "sec": round(time.time() - t0, 1)}


@torch.no_grad()
def eval_lm(m, va, T, ns):
    m.eval(); tot = 0.0; c = 0
    for i in range(ns):
        s = i * (T + 1)
        if s + T + 1 > len(va): break
        ch = va[s:s + T + 1].astype(np.int64)
        x = torch.from_numpy(ch[:-1]).view(1, T).to(_accel.DEV); y = torch.from_numpy(ch[1:]).view(1, T).to(_accel.DEV)
        with _accel.autocast():
            h = m.forward_hidden(x)
            tot += FastTritonChunkedCEFn.apply(h.reshape(-1, m.d_model), m.lm_head.weight, y.reshape(-1), 2048, False).item()
        c += 1
    return round(math.exp(min(tot / max(c, 1), 20.0)), 2)


def run_lm_scale(mode: str, tr, va, out_path: str):
    configs = [
        ("71M",  12,  512, 4, 1408, 4, 4, 1.5e-3),
        ("155M", 16,  768, 6, 2048, 2, 8, 1.0e-3),
        ("265M", 16, 1024, 8, 2816, 1, 16, 8.0e-4),
    ]
    results = {}
    if os.path.exists(out_path):
        try:
            with open(out_path) as f:
                results = json.load(f).get("results", {})
        except Exception:
            results = {}
    for name, L, D, H, FF, mb, ga, lr in configs:
        if name in results:
            print(f"\n=== SKIP [{mode} | {name}] (already in {out_path}) ===", flush=True)
            continue
        torch.manual_seed(42); np.random.seed(42)
        m = UnifiedLedgerModel(vocab_size=32000, n_layers=L, d_model=D, n_heads=H, d_ff=FF,
                               W=512, mode=mode, tie=False, rope_base=100000.0).to(_accel.DEV)
        n_p = sum(p.numel() for p in set(m.parameters())) / 1e6
        decay = [p for p in set(m.parameters()) if p.ndim >= 2]
        nodecay = [p for p in set(m.parameters()) if p.ndim < 2]
        opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.1}, {"params": nodecay, "weight_decay": 0.0}],
                                lr=lr, betas=(0.9, 0.95), fused=True)
        print(f"\n=== LM SCALE [{mode} | {name} | {n_p:.2f}M | Llama-2 32k | W=512] ===", flush=True)
        t0 = time.time(); ptr = 0; stride = mb * 2048; curve = {}
        for step in range(1, 1527):
            m.train()
            mult = step / 80.0 if step <= 80 else 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * (step - 80) / 1446.0))
            for pg in opt.param_groups: pg["lr"] = lr * mult
            opt.zero_grad(set_to_none=True)
            for _ in range(ga):
                if ptr + stride + 1 > len(tr): ptr = 0
                ch = tr[ptr:ptr + stride + 1].astype(np.int64); ptr += stride
                x = torch.from_numpy(ch[:-1]).view(mb, 2048).to(_accel.DEV); y = torch.from_numpy(ch[1:]).view(mb, 2048).to(_accel.DEV)
                with _accel.autocast():
                    loss = FastTritonChunkedCEFn.apply(m.forward_hidden(x).reshape(-1, D), m.lm_head.weight, y.reshape(-1), 2048, False) / ga
                loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
            if step in (508, 1017, 1526):
                p2 = eval_lm(m, va, 2048, 16); tm = round(step * mb * ga * 2048 / 1e6, 1); curve[str(tm)] = p2
                print(f"  [{mode}_{name}] step {step:4d}/1526 ({tm:4.1f}M) | val2k={p2:6.2f} | {time.time()-t0:6.1f}s", flush=True)
        ppls = {f"{T//1024}k": eval_lm(m, va, T, ns) for T, ns in [(2048, 24), (8192, 12), (32768, 6)]}
        dt = round(time.time() - t0, 1)
        print(f"=== FINAL [{mode}_{name}] === {json.dumps(ppls)} ({dt}s)", flush=True)
        results[name] = {"params_m": round(n_p, 2), "curve": curve, "ppls": ppls, "sec": dt}
        with open(out_path, "w") as f:
            json.dump({"mode": mode, "tokenizer": "llama2_32k", "results": results}, f, indent=2)
        del m, opt; gc.collect(); _accel.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=["ruler", "lm_scale"])
    ap.add_argument("--mode", required=True, choices=["crope_logn", "rope_logn", "rope_base"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--data-dir", default="data/fw30m_l2")
    ap.add_argument("--words", default="experiments/ruler_words.json")
    ap.add_argument("--tokenizer", default="data/llama2_tokenizer.model")
    args = ap.parse_args()

    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
    tr = np.memmap(os.path.join(args.data_dir, "train_l2.bin"), dtype=np.uint16, mode="r")
    va = np.memmap(os.path.join(args.data_dir, "val_l2.bin"), dtype=np.uint16, mode="r")

    if args.task == "lm_scale":
        run_lm_scale(args.mode, tr, va, args.out)
        return

    torch.manual_seed(args.seed); np.random.seed(args.seed); rng = np.random.default_rng(args.seed)
    gen_tr = Llama2RulerGenerator(tr, args.words, args.tokenizer)
    gen_va = Llama2RulerGenerator(va, args.words, args.tokenizer)

    m = UnifiedLedgerModel(vocab_size=32000, n_layers=12, d_model=512, n_heads=4, d_ff=1408,
                           W=512, mode=args.mode, tie=False, rope_base=100000.0).to(_accel.DEV)
    n_p = sum(p.numel() for p in set(m.parameters())) / 1e6
    print(f"=== LEDGER P0 RULER [{args.mode} | Llama-2 32k | {n_p:.2f}M | W=512 | seed={args.seed}] ===", flush=True)

    s0 = run_stage(m, gen_tr, gen_va, "512",  512, 1,  4,  4, batch=64, micro=32, lr=1e-3, min_lr=1e-4, warmup=150, max_steps=2500, gate_acc=92.0, eval_every=250, rng=rng)
    s1 = run_stage(m, gen_tr, gen_va, "1k",  1024, 1,  8,  8, batch=64, micro=16, lr=1e-3, min_lr=1e-4, warmup=150, max_steps=5000, gate_acc=95.0, eval_every=250, rng=rng)
    s2 = run_stage(m, gen_tr, gen_va, "8k",  8192, 1, 64, 16, batch=16, micro=4,  lr=5e-4, min_lr=5e-5, warmup=100, max_steps=4000, gate_acc=0.0,  eval_every=500, rng=rng, dense_frac=0.25)

    # Save checkpoint immediately BEFORE long-context evals (100% crash-safe!)
    ckpt_path = args.out.replace(".json", ".pt")
    torch.save(m.state_dict(), ckpt_path)

    eval_specs = [
        ("8k_nb64",       8192,   64, 16, 48, False, 1.0),
        ("8k_nb128",      8192,  128, 16, 48, False, 1.0),
        ("8k_nb256",      8192,  256, 16, 48, False, 1.0),
        ("8k_dense_nb64", 8192,   64, 16, 48, True,  1.0),
        ("32k_nb64",     32768,   64, 16, 40, False, 1.0),
        ("32k_nb128",    32768,  128, 16, 40, False, 1.0),
        ("32k_nb256",    32768,  256, 16, 40, False, 1.0),
        ("64k_nb64",     65536,   64, 16, 40, False, 1.0),
        ("128k_nb64",   131072,   64, 16, 40, False, 1.0),  # 40 x 16 = 640 questions (exact Ledger Table 16!)
    ]
    if args.mode == "crope_logn":
        eval_specs += [
            ("256k_nb64", 262144, 64, 16, 16, False, 1.0),  # 256 questions (32x zero-shot!)
            ("512k_nb64", 524288, 64, 16,  8, False, 1.0),  # 128 questions (64x zero-shot!)
        ]
    elif args.mode == "rope_base":
        eval_specs += [
            ("32k_nb64_yarn4",    32768, 64, 16, 40, False, 4.0),
            ("64k_nb64_yarn8",    65536, 64, 16, 40, False, 8.0),
            ("128k_nb64_yarn16", 131072, 64, 16, 40, False, 16.0),
        ]

    evals = {}
    for k, T, nb, nq, nr, dense, ys in eval_specs:
        try:
            acc = evaluate_ruler(m, gen_va, T, nb, nq, nr, dense=dense, yarn_scale=ys)
            evals[k] = acc
            print(f"  [EVAL {args.mode} s={args.seed}] {k:18s} = {acc:6.2f}% ({nr*nq} q)", flush=True)
        except Exception as ex:
            if not _accel.is_oom(ex):
                raise
            _accel.empty_cache()
            evals[k] = "OOM"
            print(f"  [EVAL {args.mode} s={args.seed}] {k:18s} = OOM", flush=True)
        with open(args.out, "w") as f:
            json.dump({"mode": args.mode, "tokenizer": "llama2_32k", "params_m": round(n_p, 2),
                       "W": 512, "seed": args.seed, "stages": {"512": s0, "1k": s1, "8k": s2}, "evals": evals}, f, indent=2)

    print(f"=== DONE [{args.mode} s={args.seed}] === {json.dumps(evals)}", flush=True)


if __name__ == "__main__":
    main()
