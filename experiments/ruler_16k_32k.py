"""
Ledger RULER 8k -> 16k -> 32k Continuation & Zero-Calibration Extrapolation Horizon Test:
  Tests whether training Contractive-RoPE + Native LogN further to 16k and 32k extends its
  lossless zero-calibration extrapolation horizon beyond 128k (256k, 512k) — directly matching
  Ledger Paper Table `tab:long` Section B (32k training -> 64k/128k/256k/512k), with ZERO YaRN
  and ZERO test-time temperature calibration!
"""
import argparse, json, math, os, time
import numpy as np
import torch
from pte import _accel
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from ruler_8k_extrap import UnifiedLedgerModel, Llama2RulerGenerator, evaluate_ruler


def forward_hidden_ckpt(model, ids):
    B, T = ids.shape
    cos, sin = model._get_rope(T, ids.device)
    from pte.visibility import expiry, nocc_x
    from pte.kernel import Index
    pte_idx = Index(nocc_x(expiry(ids, model.W)), cuda=False)
    x = model.embed(ids)
    for blk in model.blocks:
        x = checkpoint(lambda inp, _b=blk: _b(inp, pte_idx, cos, sin), x, use_reentrant=False)
    return model.norm_f(x)


def run_cont_stage(model, gen_tr, gen_va, name, T, steps, batch, micro, lr, min_lr, warmup, rng, use_ckpt=False):
    decay = [p for p in set(model.parameters()) if p.ndim >= 2]
    nodecay = [p for p in set(model.parameters()) if p.ndim < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.1}, {"params": nodecay, "weight_decay": 0.0}],
                            lr=lr, betas=(0.9, 0.95), fused=True)
    ga = max(1, batch // micro)
    t0 = time.time()
    for step in range(1, steps + 1):
        model.train()
        cur_lr = (lr * step / warmup) if step <= warmup else (min_lr + 0.5 * (lr - min_lr) * (1.0 + math.cos(math.pi * (step - warmup) / max(1, steps - warmup))))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr
        opt.zero_grad(set_to_none=True)
        loss_sum = 0.0
        for _ in range(ga):
            is_dense = (rng.random() < 0.25)
            ids, b_t, t_t, y_t, _ = gen_tr.sample_batch(micro, T, 1, 64, 16, dense=is_dense, rng=rng)
            with _accel.autocast():
                h = forward_hidden_ckpt(model, ids) if use_ckpt else model.forward_hidden(ids)
                logits = F.linear(h[b_t, t_t - 1], model.lm_head.weight).float()
                loss = F.cross_entropy(logits, y_t) / ga
            loss.backward()
            loss_sum += loss.item()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % 500 == 0 or step == steps:
            acc = evaluate_ruler(model, gen_va, T, 64, 16, 16, False, seed=999)
            print(f"  [cont {name}] step {step:4d}/{steps} | loss={loss_sum:.4f} | val_{name}={acc:6.2f}% | {time.time()-t0:6.1f}s", flush=True)
    return {"steps": steps, "sec": round(time.time() - t0, 1)}


def eval_extrap_suite(model, gen_va, tag):
    specs = [
        ("32k_nb64",   32768, 64, 16, 40),
        ("64k_nb64",   65536, 64, 16, 40),
        ("128k_nb64", 131072, 64, 16, 40),
        ("256k_nb64", 262144, 64, 16, 20),
        ("512k_nb64", 524288, 64, 16, 10),
    ]
    out = {}
    for k, T, nb, nq, nr in specs:
        try:
            acc = evaluate_ruler(model, gen_va, T, nb, nq, nr, dense=False, yarn_scale=1.0)
            out[k] = acc
            print(f"  [EVAL {tag}] {k:12s} = {acc:6.2f}% ({nr*nq} q)", flush=True)
        except Exception as ex:
            if not _accel.is_oom(ex):
                raise
            _accel.empty_cache()
            out[k] = "OOM"
            print(f"  [EVAL {tag}] {k:12s} = OOM", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--data-dir", default="data/fw30m_l2")
    ap.add_argument("--words", default="experiments/ruler_words.json")
    ap.add_argument("--tokenizer", default="data/llama2_tokenizer.model")
    args = ap.parse_args()

    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
    torch.manual_seed(args.seed); np.random.seed(args.seed); rng = np.random.default_rng(args.seed)
    tr = np.memmap(os.path.join(args.data_dir, "train_l2.bin"), dtype=np.uint16, mode="r")
    va = np.memmap(os.path.join(args.data_dir, "val_l2.bin"), dtype=np.uint16, mode="r")
    gen_tr = Llama2RulerGenerator(tr, args.words, args.tokenizer)
    gen_va = Llama2RulerGenerator(va, args.words, args.tokenizer)

    m = UnifiedLedgerModel(vocab_size=32000, n_layers=12, d_model=512, n_heads=4, d_ff=1408,
                           W=512, mode="crope_logn", tie=False, rope_base=100000.0).to(_accel.DEV)
    m.load_state_dict(torch.load(args.init, map_location=_accel.DEV, weights_only=True))
    print(f"=== LEDGER RULER 8k -> 16k -> 32k HORIZON TEST (init={args.init}) ===", flush=True)

    res = {"init": args.init, "mode": "crope_logn", "tokenizer": "llama2_32k", "W": 512, "stages": {}}

    # Stage 3: 16k (2000 steps, batch=8, micro=2, ckpt=True)
    s16 = run_cont_stage(m, gen_tr, gen_va, "16k", 16384, steps=2000, batch=8, micro=2, lr=2e-4, min_lr=2e-5, warmup=100, rng=rng, use_ckpt=True)
    torch.save(m.state_dict(), args.out.replace(".json", "_16k.pt"))
    ev16 = eval_extrap_suite(m, gen_va, "after_16k")
    res["stages"]["16k"] = {"train": s16, "evals": ev16}
    with open(args.out, "w") as f:
        json.dump(res, f, indent=2)

    # Stage 4: 32k (2000 steps, batch=8, micro=1, ckpt=True)
    s32 = run_cont_stage(m, gen_tr, gen_va, "32k", 32768, steps=2000, batch=8, micro=1, lr=1.5e-4, min_lr=1.5e-5, warmup=100, rng=rng, use_ckpt=True)
    torch.save(m.state_dict(), args.out.replace(".json", "_32k.pt"))
    ev32 = eval_extrap_suite(m, gen_va, "after_32k")
    res["stages"]["32k"] = {"train": s32, "evals": ev32}
    with open(args.out, "w") as f:
        json.dump(res, f, indent=2)
    print(f"=== DONE 16k->32k HORIZON TEST === {json.dumps(res)}", flush=True)


if __name__ == "__main__":
    main()
