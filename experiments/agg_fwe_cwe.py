"""
Ledger Table 2 Replacement — Aggregation Tasks (FWE & CWE) with Contractive-RoPE + Native LogN:
  Exact match to Ledger paper Table 2 (tab:agg) & Appendix (gen_ruler.py build_fwe / build_cwe):
    - Tokenizer: Llama-2 32,000-vocab SentencePiece
    - Model: 71.32M (12L, d=512, H=4, hd=128, d_ff=1408, W=512, rope_base=100000.0, crope_logn)
    - ZERO test-time calibration (no YaRN, no temperature sweep!)
    - Tasks:
        * --task fwe : 4k training (15,000 steps, batch=16, lr=4e-4->4e-5) -> eval 4k / 8k / 32k (200 rows each)
        * --task cwe : 4k/8k/16k variable-length training (45,000 steps, eval at 15k, 30k, 45k) ->
                       eval 4k / 8k / 16k / 32k (200 rows each, BOTH set-slot exact-match AND per-word accuracy!)
"""
import argparse, concurrent.futures, json, math, os, random, string, time
import numpy as np
import sentencepiece as spm
import torch
from pte import _accel
import torch.nn.functional as F

from ruler_8k_extrap import UnifiedLedgerModel
from pg19_lm import FullAttnModel


def _answer_logits_any(model, ids, b_t, t_t):
    h = model.forward_hidden(ids)
    return F.linear(h[b_t, t_t - 1], model.lm_head.weight).float()

CWE_HEAD = ("Below is a numbered list of words. In these words, some appear more often than others. "
            "Memorize the ones that appear most often.\n")
CWE_Q = ("\nQuestion: What are the 10 most common words in the above list? Answer: "
         "The top 10 words that appear most often in the list are:")
FWE_HEAD = ("Read the following coded text and track the frequency of each coded word. "
            "Find the three most frequently appeared coded words.\n")
FWE_Q = ("\nQuestion: What are the three most frequently appeared words in the above coded text? Answer: "
         "According to the coded text above, the three most frequently appeared words are:")


class AggGenerator:
    def __init__(self, words_json: str, sp_model: str):
        self.sp = spm.SentencePieceProcessor(model_file=sp_model)
        assert self.sp.vocab_size() == 32000
        self.bos = self.sp.bos_id()
        self.nl = self.sp.piece_to_id("<0x0A>")
        with open(words_json) as f:
            w = json.load(f)
        self.all_words = sorted(set(w["nouns"]) | set(w["adjs"]))

        def _mid(s):
            return self.sp.encode("x" + s, out_type=int)[1:]

        self._mid = _mid
        self.word_tok = {wd: _mid(" " + wd) for wd in self.all_words}
        seen = set()
        self.single_words = []
        for wd in self.all_words:
            t = self.word_tok[wd]
            if len(t) == 1 and t[0] not in seen:
                seen.add(t[0])
                self.single_words.append((wd, t[0]))
        self.comma_tok = _mid(",")[0]
        self.cwe_head = self.sp.encode(CWE_HEAD, out_type=int)
        self.cwe_first = self.sp.encode(CWE_HEAD + "1.", out_type=int)[len(self.cwe_head):]
        self.cwe_q = _mid(CWE_Q)
        self.fwe_head = self.sp.encode(FWE_HEAD, out_type=int)
        self.fwe_q = _mid(FWE_Q)
        self.num_tok_cache = {i: _mid(f" {i}.") for i in range(2, 12000)}
        self.num_tok_len = np.array([0, len(self.cwe_first)] + [len(self.num_tok_cache[i]) for i in range(2, 12000)], dtype=np.int64)
        self.num_tok_cum = np.cumsum(self.num_tok_len)

        # Precompute avg token len for FWE coded words
        r = random.Random(20260101)
        ws = ["".join(r.choice(string.ascii_lowercase) for _ in range(r.randint(3, 6))) for _ in range(256)]
        self.fwe_avg_tok = sum(len(_mid(" " + wd)) for wd in ws) / len(ws)
        self.zipf_p = np.arange(1, 2001, dtype=np.float64) ** (-2.0)
        self.zipf_p /= self.zipf_p.sum()

    def sample_fwe_row(self, seq_len: int, rng: random.Random, np_rng: np.random.Generator):
        n_vocab = 2000
        vocab, seen = [], set()
        while len(vocab) < n_vocab:
            w = "".join(rng.choice(string.ascii_lowercase) for _ in range(rng.randint(3, 6)))
            if w not in seen:
                seen.add(w); vocab.append(w)
        wtok_cache = {}
        def wtok(i, first=False):
            key = (i, first)
            if key not in wtok_cache:
                t = self._mid(("\n" if first else " ") + vocab[i])
                wtok_cache[key] = t[1:] if first else t
            return wtok_cache[key]

        fixed = 1 + len(self.fwe_head) + len(self.fwe_q) + 1
        budget = seq_len - fixed
        total = max(64, int(budget / self.fwe_avg_tok))
        for _ in range(100):
            counts = np_rng.multinomial(total, self.zipf_p)
            top = [int(x) for x in np.argsort(-counts)[:4]]
            c = [int(counts[i]) for i in top]
            if c[3] < 1 or any(c[k] <= c[k + 1] for k in range(3)):
                continue
            ans = self._mid(" " + ", ".join(vocab[i] for i in top[:3]))
            tok_len = fixed + len(ans) + sum(int(counts[i]) * len(wtok(i)) for i in range(n_vocab) if counts[i])
            if tok_len > seq_len - 4:
                total = max(64, min(total - 1, int(total * (seq_len - 4) / tok_len)))
                continue
            if tok_len < 0.88 * seq_len:
                total = int(total * min(0.96 * seq_len / tok_len, 1.5)) + 1
                continue
            stream = []
            for i in range(n_vocab):
                if counts[i]:
                    stream.extend([i] * int(counts[i]))
            rng.shuffle(stream)
            toks = [self.bos] + self.fwe_head
            for j, i in enumerate(stream):
                toks.extend(wtok(i, first=(j == 0)))
            toks.extend(self.fwe_q)
            ans_start = len(toks)
            toks.extend(ans)
            toks.append(self.nl)
            if len(toks) <= seq_len:
                toks.extend([self.nl] * (seq_len - len(toks)))
                return toks, ans_start, len(ans), None
        return None

    def sample_cwe_row(self, seq_len: int, rng: random.Random):
        num_cw = 10
        ans_len = 2 * num_cw - 1
        fixed = 1 + len(self.cwe_head) + len(self.cwe_q) + ans_len + 1
        budget = seq_len - fixed
        cw = rng.sample(self.single_words, num_cw)
        cw_set = {w for w, _ in cw}
        unc = [w for w in self.all_words if w not in cw_set]
        rng.shuffle(unc)
        w_lens = np.array([len(self.word_tok[w]) for w in unc], dtype=np.int64)
        w_cum = np.concatenate(([0], np.cumsum(w_lens)))

        def exact_cost(f, s):
            n_it = num_cw * (10 * f) + f * s
            if n_it >= len(self.num_tok_cum):
                return seq_len + 1
            return fixed + int(self.num_tok_cum[n_it]) + num_cw * (10 * f) + f * int(w_cum[s])

        # Exact gen_ruler.py _cwe_plan: start at f=3, binary search s; if vocab exhausted (<90% full), increment f!
        freq_ucw, n_uc = None, None
        for f in range(3, 60):
            if exact_cost(f, 0) > seq_len - 4:
                break
            lo, hi = 0, len(unc)
            while lo < hi:
                mid = (lo + hi + 1) // 2
                if exact_cost(f, mid) <= seq_len - 4:
                    lo = mid
                else:
                    hi = mid - 1
            if exact_cost(f, lo) >= int(0.90 * seq_len) or lo < len(unc):
                freq_ucw, n_uc = f, lo
                break
        if freq_ucw is None:
            return None

        freq_cw = 10 * freq_ucw
        items = [(w, wid) for w, wid in cw for _ in range(freq_cw)]
        items += [(w, None) for w in unc[:n_uc] for _ in range(freq_ucw)]
        rng.shuffle(items)
        order = list(range(num_cw))
        rng.shuffle(order)
        ans_words = [cw[i][0] for i in order]
        ans = self._mid(" " + ", ".join(ans_words))
        if len(ans) != ans_len:
            return None

        toks = [self.bos] + self.cwe_head + self.cwe_first
        for i, (w, wid) in enumerate(items, 1):
            if i > 1:
                toks.extend(self.num_tok_cache[i])
            toks.extend([wid] if wid is not None else self.word_tok[w])
        toks.extend(self.cwe_q)
        ans_start = len(toks)
        toks.extend(ans)
        toks.append(self.nl)
        if len(toks) > seq_len or len(toks) < int(0.88 * seq_len):
            return None
        cw_id_set = {wid for _, wid in cw}
        toks.extend([self.nl] * (seq_len - len(toks)))
        return toks, ans_start, len(ans), cw_id_set

    def sample_batch(self, B, seq_len, task, rng, np_rng, dev=_accel.DEV):
        ids = np.zeros((B, seq_len), dtype=np.int64)
        b_list, t_list, meta = [], [], []
        for bi in range(B):
            res = None
            while res is None:
                res = self.sample_fwe_row(seq_len, rng, np_rng) if task == "fwe" else self.sample_cwe_row(seq_len, rng)
            toks, ans_s, ans_l, cw_set = res
            ids[bi, :] = toks
            for j in range(ans_l):
                b_list.append(bi)
                t_list.append(ans_s + j)
            meta.append((ans_s, ans_l, cw_set))
        ids_t = torch.from_numpy(ids).to(dev, non_blocking=True)
        b_t = torch.tensor(b_list, dtype=torch.long, device=dev)
        t_t = torch.tensor(t_list, dtype=torch.long, device=dev)
        y_t = ids_t[b_t, t_t]
        return ids_t, b_t, t_t, y_t, meta


@torch.no_grad()
def evaluate_agg(model, gen, task, seq_len, n_rows=200, seed=12345):
    model.eval()
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)
    bs = 8 if seq_len <= 4096 else (4 if seq_len <= 8192 else 2)
    em_ok = 0
    word_ok = 0
    word_tot = 0
    done = 0
    while done < n_rows:
        b = min(bs, n_rows - done)
        ids, b_t, t_t, y_t, meta = gen.sample_batch(b, seq_len, task, rng, np_rng)
        with _accel.autocast():
            logits = _answer_logits_any(model, ids, b_t, t_t)
        preds = logits.argmax(dim=-1).cpu().tolist()
        trues = y_t.cpu().tolist()
        ptr = 0
        for ans_s, ans_l, cw_set in meta:
            p_row = preds[ptr:ptr + ans_l]
            t_row = trues[ptr:ptr + ans_l]
            ptr += ans_l
            if task == "fwe":
                if p_row == t_row:
                    em_ok += 1
            else:
                # Exact gen_ruler.py set_slots: allowed set at slot k is t_row[2*k], t_row[2*(k+1)], ..., t_row[18]
                all_good = True
                for k in range(10):
                    allowed = {t_row[2 * j] for j in range(k, 10)}
                    word_tot += 1
                    if p_row[2 * k] in allowed:
                        word_ok += 1
                    else:
                        all_good = False
                    if k < 9 and p_row[2 * k + 1] != t_row[2 * k + 1]:
                        all_good = False
                if all_good:
                    em_ok += 1
        done += b
    _accel.empty_cache()
    em = round(100.0 * em_ok / max(n_rows, 1), 2)
    if task == "cwe":
        wa = round(100.0 * word_ok / max(word_tot, 1), 2)
        return {"em": em, "word_acc": wa}
    return {"em": em}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=["fwe", "cwe"])
    ap.add_argument("--mode", default="crope_logn", choices=["crope_logn", "full_attn"])
    ap.add_argument("--steps", type=int, default=15000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--init", type=str, default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--words", default="experiments/ruler_words.json")
    ap.add_argument("--tokenizer", default="data/llama2_tokenizer.model")
    args = ap.parse_args()

    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    rng = random.Random(args.seed); np_rng = np.random.default_rng(args.seed)
    gen = AggGenerator(args.words, args.tokenizer)

    if args.mode == "full_attn":
        m = FullAttnModel(vocab_size=32000, n_layers=12, d_model=512, n_heads=4, d_ff=1408, rope_base=100000.0).to(_accel.DEV)
    else:
        m = UnifiedLedgerModel(vocab_size=32000, n_layers=12, d_model=512, n_heads=4, d_ff=1408,
                               W=512, mode="crope_logn", tie=False, rope_base=100000.0).to(_accel.DEV)
    if args.init and os.path.exists(args.init):
        m.load_state_dict(torch.load(args.init, map_location=_accel.DEV, weights_only=True))
        print(f"Loaded --init checkpoint: {args.init}", flush=True)
    n_p = sum(p.numel() for p in set(m.parameters())) / 1e6
    decay = [p for p in set(m.parameters()) if p.ndim >= 2]
    nodecay = [p for p in set(m.parameters()) if p.ndim < 2]
    lr, min_lr, warmup = 4e-4, 4e-5, 200
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.1}, {"params": nodecay, "weight_decay": 0.0}],
                            lr=lr, betas=(0.9, 0.95), fused=True)

    print(f"=== LEDGER TABLE-2 AGG [{args.task} | {args.mode} | Llama-2 32k | {n_p:.2f}M | steps={args.steps} | seed={args.seed}] ===", flush=True)
    seq_lens = [4096] if args.task == "fwe" else [4096, 8192, 16384]
    checkpoints = [args.steps] if args.task == "fwe" else [s for s in (15000, 30000, 45000) if s <= args.steps]
    results = {}
    t0 = time.time()

    # Parallel CPU prefetch pool so CWE 16k list generation never starves the GPU
    pool = concurrent.futures.ThreadPoolExecutor(max_workers=6)

    def _make_cpu_step(step_idx):
        L = seq_lens[step_idx % len(seq_lens)]
        micro = 8 if L <= 4096 else (4 if L <= 8192 else 2)
        ga = 16 // micro
        r_loc = random.Random(args.seed * 10_000_000 + step_idx)
        n_loc = np.random.default_rng(args.seed * 10_000_000 + step_idx)
        batches = []
        for _ in range(ga):
            ids, b_t, t_t, y_t, _ = gen.sample_batch(micro, L, args.task, r_loc, n_loc, dev="cpu")
            batches.append((ids, b_t, t_t, y_t))
        return batches

    prefetch = {s: pool.submit(_make_cpu_step, s) for s in range(1, min(9, args.steps + 1))}

    for step in range(1, args.steps + 1):
        m.train()
        cur_lr = (lr * step / warmup) if step <= warmup else (min_lr + 0.5 * (lr - min_lr) * (1.0 + math.cos(math.pi * (step - warmup) / max(1, args.steps - warmup))))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr
        opt.zero_grad(set_to_none=True)
        batches = prefetch.pop(step).result()
        if step + 8 <= args.steps:
            prefetch[step + 8] = pool.submit(_make_cpu_step, step + 8)
        ga = len(batches)
        loss_sum = 0.0
        for ids, b_t, t_t, y_t in batches:
            ids = ids.to(_accel.DEV, non_blocking=True); b_t = b_t.to(_accel.DEV, non_blocking=True)
            t_t = t_t.to(_accel.DEV, non_blocking=True); y_t = y_t.to(_accel.DEV, non_blocking=True)
            with _accel.autocast():
                logits = _answer_logits_any(m, ids, b_t, t_t)
                loss = F.cross_entropy(logits, y_t) / ga
            loss.backward()
            loss_sum += loss.item()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()

        if step % 1500 == 0:
            ev4 = evaluate_agg(m, gen, args.task, 4096, n_rows=64, seed=999)
            print(f"  [{args.task}] step {step:5d}/{args.steps} | loss={loss_sum:.4f} | val4k={ev4} | {time.time()-t0:6.1f}s", flush=True)

        if step in checkpoints:
            eval_lens = [4096, 8192, 32768] if args.task == "fwe" else [4096, 8192, 16384, 32768]
            ev_dict = {}
            for el in eval_lens:
                ev_dict[f"{el//1024}k"] = evaluate_agg(m, gen, args.task, el, n_rows=200, seed=12345)
            results[f"step{step}"] = ev_dict
            print(f"=== CHECKPOINT [{args.task} step={step}] === {json.dumps(ev_dict)} ({time.time()-t0:.1f}s)", flush=True)
            with open(args.out, "w") as f:
                json.dump({"task": args.task, "mode": args.mode, "tokenizer": "llama2_32k",
                           "params_m": round(n_p, 2), "W": 512 if args.mode != "full_attn" else 0, "seed": args.seed, "results": results}, f, indent=2)
            torch.save(m.state_dict(), args.out.replace(".json", f"_step{step}.pt"))


if __name__ == "__main__":
    main()
