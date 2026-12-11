import argparse, json, sys, time
import numpy as np
import torch
from pte import _accel

sys.path.insert(0, ".")
from ruler_8k_extrap import UnifiedLedgerModel, Llama2RulerGenerator, evaluate_ruler


def sample_proximal_batch(gen, B, T, nb, n_prox, prox_window, rng, dev=_accel.DEV):
    """
    Total length T (e.g. 131072), nb bindings total (e.g. 64):
      - n_prox target needles placed inside [body_len - prox_window, body_len)
      - (nb - n_prox) distractor needles placed uniformly across [0, body_len - prox_window)
      - Queries ask ONLY the n_prox proximal target needles.
    Also tracks exact distance from each needle's value start to its query answer start.
    """
    ids = np.zeros((B, T), dtype=np.int64)
    b_list, t_list, qid_list = [], [], []
    dists = []
    max_bg = len(gen.bg) - T - 64

    for bi in range(B):
        k_ids = rng.choice(len(gen.key_toks), size=nb, replace=False)
        vals = rng.integers(0, 10, size=(nb, 7))
        needles = [
            gen.needle_pre + gen.key_toks[k_ids[i]] + gen.needle_mid + [gen.digit_toks[d] for d in vals[i]] + gen.needle_end
            for i in range(nb)
        ]
        # First n_prox needles are the proximal targets; remaining are far distractors
        q_sel = np.arange(n_prox)
        rng.shuffle(q_sel)
        q_tokens, q_ans_rel = [], []
        for qi in q_sel:
            q_tokens.extend(gen.q_pre)
            q_tokens.extend(gen.key_toks[k_ids[qi]])
            q_tokens.extend(gen.q_mid)
            ans_start = len(q_tokens)
            q_tokens.extend([gen.digit_toks[d] for d in vals[qi]])
            q_ans_rel.append((qi, ans_start, 7))
            q_tokens.extend(gen.q_end)

        body_len = T - len(q_tokens)
        bg_s = int(rng.integers(0, max_bg))
        body = gen.bg[bg_s:bg_s + body_len].tolist()

        # Place far distractors in [0, body_len - prox_window)
        far_len = body_len - prox_window
        n_far = nb - n_prox
        if n_far > 0:
            seg_far = far_len // n_far
            for idx_f, ni in enumerate(range(n_prox, nb)):
                nd = needles[ni]
                pos = idx_f * seg_far + int(rng.integers(0, max(1, seg_far - len(nd))))
                body[pos:pos + len(nd)] = nd

        # Place proximal targets in [body_len - prox_window, body_len)
        seg_p = prox_window // n_prox
        needle_pos = {}
        for idx_p in range(n_prox):
            nd = needles[idx_p]
            assert seg_p >= len(nd), f"prox_window={prox_window} too small for n_prox={n_prox} (nd len {len(nd)})"
            pos = far_len + idx_p * seg_p + int(rng.integers(0, max(1, seg_p - len(nd))))
            body[pos:pos + len(nd)] = nd
            needle_pos[idx_p] = pos

        seq = body + q_tokens
        ids[bi, :] = seq[:T]
        for qi_idx, (orig_ni, rel_s, rel_l) in enumerate(q_ans_rel):
            ans_abs = body_len + rel_s
            dists.append(ans_abs - needle_pos[orig_ni])
            for j in range(rel_l):
                b_list.append(bi)
                t_list.append(ans_abs + j)
                qid_list.append(bi * 1000 + qi_idx)

    ids_t = torch.from_numpy(ids).to(dev, non_blocking=True)
    b_t = torch.tensor(b_list, dtype=torch.long, device=dev)
    t_t = torch.tensor(t_list, dtype=torch.long, device=dev)
    y_t = ids_t[b_t, t_t]
    qid_t = torch.tensor(qid_list, dtype=torch.long, device=dev)
    return ids_t, b_t, t_t, y_t, qid_t, dists


@torch.no_grad()
def eval_proximal(model, gen, T, nb, n_prox, prox_window, n_rows, seed=12345):
    model.eval()
    rng = np.random.default_rng(seed)
    correct_q = 0
    total_q = 0
    all_dists = []
    for _ in range(n_rows):
        ids, b_t, t_t, y_t, qid_t, dists = sample_proximal_batch(gen, 1, T, nb, n_prox, prox_window, rng)
        all_dists.extend(dists)
        with _accel.autocast():
            logits = model.answer_logits(ids, b_t, t_t)
        preds = logits.argmax(dim=-1)
        eq = (preds == y_t)
        for q in qid_t.unique():
            m = (qid_t == q)
            total_q += 1
            if eq[m].all().item():
                correct_q += 1
    _accel.empty_cache()
    return {
        "em": round(100.0 * correct_q / max(total_q, 1), 2),
        "correct": correct_q,
        "total": total_q,
        "max_dist": int(max(all_dists)),
        "mean_dist": round(float(np.mean(all_dists)), 1),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", nargs="+", required=True)
    ap.add_argument("--modes", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--data-dir", default="data/fw30m_l2")
    ap.add_argument("--words", default="experiments/ruler_words.json")
    ap.add_argument("--tokenizer", default="data/llama2_tokenizer.model")
    args = ap.parse_args()

    va = np.memmap(os.path.join(args.data_dir, "val_l2.bin"), dtype=np.uint16, mode="r")
    gen = Llama2RulerGenerator(va, args.words, args.tokenizer)
    T = 131072
    results = {}
    for ckpt, mode in zip(args.ckpts, args.modes):
        t0 = time.time()
        print(f"\n=== Evaluating {ckpt} (mode={mode}) at T=128k ===", flush=True)
        m = UnifiedLedgerModel(vocab_size=32000, n_layers=12, d_model=512, n_heads=4, d_ff=1408,
                               W=512, mode=mode, tie=False, rope_base=100000.0).to(_accel.DEV)
        sd = torch.load(ckpt, map_location=_accel.DEV, weights_only=True)
        m.load_state_dict(sd)
        m.eval()

        # 1. Proximal <= 512 (exact match to Appendix H RoPE proximal test: target within 512 tokens inside 128k bg)
        #    Place 4 targets in [body_len - 400, body_len) so even the 4th query has distance <= 512
        r_p512 = eval_proximal(m, gen, T, nb=64, n_prox=4, prox_window=400, n_rows=80, seed=12345)
        print(f"  128k bg, target <=512 (320q): {r_p512}", flush=True)

        # 2. Proximal <= 8k (user question: 128k total length, asking only <=8k distance questions)
        r_p8k = eval_proximal(m, gen, T, nb=64, n_prox=16, prox_window=7600, n_rows=20, seed=12345)
        print(f"  128k bg, target <=8k  (320q): {r_p8k}", flush=True)

        # 3. Sanity check: uniform 128k nb64 (10 rows = 160q)
        r_unif = evaluate_ruler(m, gen, T, 64, 16, 10, dense=False, seed=12345)
        print(f"  128k uniform sanity   (160q): {r_unif}% | elapsed={time.time()-t0:.1f}s", flush=True)

        results[ckpt] = {
            "mode": mode,
            "prox_512": r_p512,
            "prox_8k": r_p8k,
            "uniform_160q_sanity": r_unif,
        }
        del m
        _accel.empty_cache()

    with open(args.out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved to {args.out}", flush=True)


if __name__ == "__main__":
    main()
