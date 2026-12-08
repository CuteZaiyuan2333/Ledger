"""vLLM 插件簿记(Book)对定义:每步 admit 之后页内位置集合 = S(t)。"""
import os, random, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import torch
from pte.visibility import dense_reference
from pte.serve import vllm as sv


def test_book_matches_reference():
    rng = random.Random(0)
    for trial in range(40):
        L = rng.choice([5, 64, 300, 900]); V = rng.choice([1, 3, 20, 500]); W = rng.choice([0, 1, 4, 64, 512])
        sink = rng.choice([0, 0, 4])
        ids = torch.randint(0, V, (1, L))
        ref = dense_reference(ids, W, sink=sink)[0]
        cfg = sv.Cfg(on=True, W=W, sink=sink, cap=L + 1, maxseq=2)
        bk = sv.Book(cfg, prompt_len=1)
        for t in range(L):
            bk.begin_step(); bk.admit(t, int(ids[0, t]))
            got = sorted(bk.slot_pos)
            want = ref[t].nonzero().flatten().tolist()
            assert got == want, (trial, L, V, W, sink, t, got, want)
            assert bk.nlive == len(want)
        bk.release()


if __name__ == "__main__":
    test_book_matches_reference(); print("ok test_book_matches_reference")
